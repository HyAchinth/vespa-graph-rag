import uuid
import json
import os
from typing import List
from pinecone import Pinecone
from neo4j import GraphDatabase
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.pydantic_v1 import BaseModel, Field
from config import (
    PINECONE_API_KEY, 
    PINECONE_INDEX_NAME, 
    NEO4J_URI, 
    NEO4J_AUTH, 
    CORPUS_PATH
)

# Initialize Connections
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(PINECONE_INDEX_NAME)
driver = GraphDatabase.driver(NEO4J_URI, auth=NEO4J_AUTH)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
llm = ChatOpenAI(model="gpt-4-turbo", temperature=0)

# --- Define Schema ---
class ConceptRelation(BaseModel):
    source: str = Field(description="The source concept, e.g., 'Indexing'")
    target: str = Field(description="The related concept, e.g., 'Memory'")
    relationship: str = Field(description="The type of link, e.g., 'REQUIRES', 'IMPROVES'")
    description: str = Field(description="Context about the source concept")

class GraphExtraction(BaseModel):
    concepts: List[ConceptRelation]

# --- BM25 Corpus Management ---
def _update_bm25_corpus(concept_id: str, text_content: str):
    """
    Maintains a local JSON file of all concepts and their descriptions.
    This is used by the Retriever's BM25 component for exact keyword matching.
    """
    corpus = []
    if os.path.exists(CORPUS_PATH):
        with open(CORPUS_PATH, "r") as f:
            try:
                corpus = json.load(f)
            except json.JSONDecodeError:
                corpus = []

    # Idempotency check: Don't add if ID already exists
    if not any(doc['id'] == concept_id for doc in corpus):
        corpus.append({"id": concept_id, "text": text_content})
        
        # Atomic-ish write: ensure directory exists
        os.makedirs(os.path.dirname(CORPUS_PATH), exist_ok=True)
        with open(CORPUS_PATH, "w") as f:
            json.dump(corpus, f, indent=4)

# --- Core Ingestion Logic ---
def ingest_document(text_chunk: str):
    """
    1. Deterministic Chunking (Neo4j)
    2. LLM Graph Extraction
    3. Pinecone Vector Upsert
    4. BM25 Local Indexing  
    5. Graph Lattice Linking
    """
    print(f"Processing chunk: {text_chunk[:50]}...")
    
    # 1. Deterministic Chunk ID (The "Anchor")
    chunk_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, text_chunk.strip()))
    _write_chunk_node(chunk_id, text_chunk)
    
    # 2. LLM Extraction
    structured_llm = llm.with_structured_output(GraphExtraction)
    extraction = structured_llm.invoke(f"Extract technical concepts from: {text_chunk}")

    for item in extraction.concepts:
        # 3. Deterministic Concept IDs
        source_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, item.source.lower().strip()))
        target_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, item.target.lower().strip()))

        # 4. Pinecone Upsert (Semantic Entry Point)
        concept_context = f"{item.source}: {item.description}"
        vector = embeddings.embed_query(concept_context)
        index.upsert(vectors=[{
            "id": source_id, 
            "values": vector, 
            "metadata": {
                "name": item.source, 
                "node_id": source_id, 
                "type": "concept",
                "description": item.description
            }
        }])
        
        # 5. BM25 Local Update (Keyword Entry Point)
        # We index the concept name and description for exact matching
        _update_bm25_corpus(source_id, concept_context)
        
        # 6. Neo4j Graph Structure
        _write_graph_structure(source_id, item.source, target_id, item.target, item.relationship)
        
        # 7. Lattice Linking (Concept -> Chunk)
        _link_concept_to_chunk(source_id, chunk_id)
        _link_concept_to_chunk(target_id, chunk_id)

    print(f"✅ Ingested Chunk {chunk_id} with {len(extraction.concepts)} relations.")

def _write_chunk_node(chunk_id, text):
    query = """
    MERGE (c:Chunk {id: $chunk_id})
    ON CREATE SET c.text = $text
    """
    with driver.session() as session:
        session.run(query, chunk_id=chunk_id, text=text)

def _write_graph_structure(source_id, source_name, target_id, target_name, relation_type):
    query = """
    MERGE (a:Concept {id: $source_id})
    ON CREATE SET a.name = $source_name
    
    MERGE (b:Concept {id: $target_id})
    ON CREATE SET b.name = $target_name
    
    MERGE (a)-[:CONNECTED_TO {type: $rel_type}]->(b)
    """
    with driver.session() as session:
        session.run(query, 
                    source_id=source_id, source_name=source_name,
                    target_id=target_id, target_name=target_name,
                    rel_type=relation_type)

def _link_concept_to_chunk(concept_id, chunk_id):
    query = """
    MATCH (c:Concept {id: $concept_id})
    MATCH (ch:Chunk {id: $chunk_id})
    MERGE (c)-[:MENTIONED_IN]->(ch)
    """
    with driver.session() as session:
        session.run(query, concept_id=concept_id, chunk_id=chunk_id)

def close():
    driver.close()