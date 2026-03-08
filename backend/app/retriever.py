import json
import os
import asyncio
from typing import List
from rank_bm25 import BM25Okapi
from pinecone import Pinecone
from neo4j import GraphDatabase
from langchain_openai import OpenAIEmbeddings
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.core import QueryBundle
from config import (
    PINECONE_API_KEY, 
    PINECONE_INDEX_NAME, 
    NEO4J_URI, 
    NEO4J_AUTH, 
    CORPUS_PATH
)

class GraphRAGRetriever(BaseRetriever):
    """
    A Production Hybrid Retriever that:
    1. Runs Semantic Search (Pinecone) and Keyword Search (BM25) in parallel.
    2. Deduplicates 'Concept' entry points.
    3. Traverses Neo4j to retrieve the raw document chunks.
    """
    
    def __init__(self):
        # Initialize Connections
        self.pc = Pinecone(api_key=PINECONE_API_KEY)
        self.index = self.pc.Index(PINECONE_INDEX_NAME)
        self.driver = GraphDatabase.driver(NEO4J_URI, auth=NEO4J_AUTH)
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        
        # --- BM25 Initialization ---
        # Load the corpus generated during ingestion for exact keyword lookups
        if not os.path.exists(CORPUS_PATH):
            print(f"⚠️ Warning: BM25 corpus not found at {CORPUS_PATH}. Keyword search will be disabled.")
            self.bm25 = None
            self.corpus_data = []
        else:
            with open(CORPUS_PATH, "r") as f:
                self.corpus_data = json.load(f) # List of {"id": ..., "text": ...}
            
            # Tokenize the descriptions for BM25
            tokenized_corpus = [doc["text"].lower().split() for doc in self.corpus_data]
            self.bm25 = BM25Okapi(tokenized_corpus)
            
        super().__init__()

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        """Synchronous fallback (Required by LlamaIndex Base Class)"""
        # Run the async logic in a loop if called synchronously
        return asyncio.run(self._aretrieve(query_bundle))

    async def _aretrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        """
        The core Async Retrieval logic for high-concurrency (FastAPI + WebSockets).
        """
        query_str = query_bundle.query_str
        
        # 1. Parallel Search: Vector + Keyword
        # This reduces latency by not waiting for Pinecone before starting BM25
        semantic_task = asyncio.to_thread(self._get_semantic_ids, query_str)
        keyword_task = asyncio.to_thread(self._get_keyword_ids, query_str)
        
        semantic_ids, keyword_ids = await asyncio.gather(semantic_task, keyword_task)
        
        # 2. Hybrid Deduplication
        # Combine results to find the best 'Concept' entry points
        combined_concept_ids = list(set(semantic_ids + keyword_ids))
        
        if not combined_concept_ids:
            return []

        # 3. Graph Traversal (Neo4j)
        # Hop from Concept ID -> Linked Chunk -> Return Raw Text
        return self._fetch_chunks_from_graph(combined_concept_ids)

    def _get_semantic_ids(self, query: str) -> List[str]:
        """Fetches top concept IDs from Pinecone based on meaning."""
        vector = self.embeddings.embed_query(query)
        results = self.index.query(vector=vector, top_k=5, include_metadata=True)
        return [match['metadata']['node_id'] for match in results['matches']]

    def _get_keyword_ids(self, query: str) -> List[str]:
        """Fetches concept IDs from local BM25 index based on exact terms (e.g. 'rank-profile')."""
        if not self.bm25:
            return []
            
        tokenized_query = query.lower().split()
        # Get top 3 exact matches
        top_n = self.bm25.get_top_n(tokenized_query, self.corpus_data, n=3)
        return [doc["id"] for doc in top_n]

    def _fetch_chunks_from_graph(self, concept_ids: List[str]) -> List[NodeWithScore]:
        """Queries Neo4j to pull the relevant text chunks linked to the discovered concepts."""
        cypher_query = """
        MATCH (c:Concept)-[:MENTIONED_IN]->(ch:Chunk)
        WHERE c.id IN $concept_ids
        RETURN c.name as concept_name, ch.text as chunk_text, ch.id as chunk_id
        LIMIT 6
        """
        
        nodes = []
        with self.driver.session() as session:
            result = session.run(cypher_query, concept_ids=concept_ids)
            
            for record in result:
                # We inject the 'Reasoning' (Relevant Concept) into the text so the LLM 
                # knows why this chunk was retrieved.
                final_text = f"Context Source ({record['concept_name']}):\n{record['chunk_text']}"
                
                node = NodeWithScore(
                    node=TextNode(
                        text=final_text,
                        id_=record['chunk_id'],
                        metadata={"concept": record['concept_name']}
                    ),
                    score=1.0  # Graph-verified links are treated as highly relevant
                )
                nodes.append(node)
                
        return nodes