# Vespa.ai Technical Assistant — Agentic GraphRAG

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-14-black?logo=next.js&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Agentic-orange)
![Neo4j](https://img.shields.io/badge/Neo4j-5.16-008CC1?logo=neo4j&logoColor=white)
![Pinecone](https://img.shields.io/badge/Pinecone-Vector_DB-6B46C1)
![License](https://img.shields.io/badge/License-MIT-green)

**A production-grade, multi-agentic AI assistant for expert-level Vespa.ai system design guidance.**  
Combines hybrid retrieval, knowledge graph traversal, and an autonomous LLM Judge — all streamed in real time.

[Features](#features) · [Architecture](#architecture) · [Tech Stack](#tech-stack) · [Getting Started](#getting-started) · [Configuration](#configuration)

</div>

---

## Overview

Standard RAG fails on deep technical documentation — it can't handle specific identifiers like `rank-profile` or `HNSW`, and it hallucinates when context is thin. This assistant solves that with a three-layer approach:

1. **Hybrid retrieval** that combines semantic vector search with BM25 exact-keyword matching in parallel
2. **Knowledge graph traversal** via Neo4j to hop between related technical concepts before generating
3. **Autonomous quality control** via an LLM-as-a-Judge critic that rewrites failed queries automatically

The result is a system that either returns a verified, grounded answer or tells you it couldn't find one — never a confident hallucination.

---

## Features

| Feature | Description |
|---|---|
| **Hybrid Search** | Pinecone (semantic) + BM25 (keyword) run in parallel. Catches both conceptual queries and exact technical identifiers. |
| **Knowledge Graph (Neo4j)** | Technical concepts are linked as nodes. The agent traverses concept → chunk relationships to retrieve the most contextually dense passages. |
| **LLM-as-a-Judge** | A GPT-4o critic evaluates every response for *Faithfulness* and *Contextual Relevancy* using DeepEval metrics. Failed responses trigger autonomous query rewriting (up to 3 retries). |
| **Semantic Cache** | Vector similarity matching on previous queries delivers sub-500ms responses for semantically equivalent questions without re-invoking the agent. |
| **Real-time Streaming** | FastAPI WebSockets push live agent step updates (`retrieve → generate → critic`) to the Next.js UI as they happen. |
| **Observability** | Arize Phoenix traces every agent step — token usage, latency, retrieval scores, and reasoning chains — in a local UI. |

---

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                       User Query (Next.js)                   │
└──────────────────────────────┬───────────────────────────────┘
                               │ WebSocket
┌──────────────────────────────▼───────────────────────────────┐
│                   FastAPI + Semantic Cache                   │
│                                                              │
│   Cache Hit ──────────────────────────────► instant response │
│                                                              │
└──────────────────────────────┬───────────────────────────────┘
                               │ Cache Miss
┌──────────────────────────────▼───────────────────────────────┐
│                  LangGraph Agentic Workflow                  │
│                                                              │
│  ┌───────────┐      ┌───────────┐      ┌─────────────────┐   │
│  │  RETRIEVE │─────►│  GENERATE │─────►│     CRITIC      │   │
│  │           │      │           │      │  (DeepEval)     │   │
│  │ Pinecone  │      │ GPT-4     │      │                 │   │
│  │ + BM25    │      │ Turbo     │      │ Faithfulness    │   │
│  │ + Neo4j   │      │           │      │ + Relevancy     │   │
│  └─────▲─────┘      └─────▲─────┘      └────────┬────┬───┘   │
│        │                  │                     │    │       │
│        │ retry_retrieval  │ retry_generation    │ approved   │
│        └──────────────────┴─────────────────────┘    ▼       │
│                                                      │       │
│                                                      │       │
└──────────────────────────────────────────────────────┼───────┘
                                                       │
                                                       │
┌──────────────────────────────────────────────────────▼───────┐
│               Verified Answer → Streamed to Client           │
└──────────────────────────────────────────────────────────────┘
```

### Ingestion Pipeline

```
vespa_docs.txt
     │
     ▼
Chunk Splitting (deterministic UUIDs)
     │
     ├──► Neo4j  →  Chunk nodes with raw text
     │
     ├──► LLM Graph Extraction  →  ConceptRelation pairs
     │         │
     │         ├──► Pinecone  →  Concept vectors (semantic entry point)
     │         ├──► Neo4j     →  Concept nodes + CONNECTED_TO edges
     │         └──► BM25      →  corpus.json (keyword entry point)
     │
     └──► MENTIONED_IN edges linking Concepts → Chunks
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Frontend** | Next.js 14 (App Router), TypeScript, Tailwind CSS, Lucide Icons |
| **Backend** | FastAPI, Python 3.11, WebSockets, Uvicorn |
| **Orchestration** | LangChain, LangGraph (StateGraph) |
| **Vector DB** | Pinecone (`text-embedding-3-small`) |
| **Graph DB** | Neo4j 5.16 |
| **Keyword Search** | BM25 Okapi (rank-bm25) |
| **LLM Models** | GPT-4 Turbo (generation), GPT-4o (critic), GPT-4o Mini (query rewriter) |
| **Evaluation** | DeepEval — FaithfulnessMetric, ContextualRelevancyMetric |
| **Observability** | Arize Phoenix (LangChain + LlamaIndex instrumentation) |
| **Deployment** | Docker, Docker Compose |

---

## Project Structure

```
vespa-ai-assistant/
├── backend/
│   ├── app/
│   │   ├── config.py          # Environment variables + Arize Phoenix setup
│   │   ├── ingest.py          # Document ingestion: Neo4j + Pinecone + BM25
│   │   ├── retriever.py       # Hybrid retriever: Vector + BM25 + Graph traversal
│   │   ├── graph_agent.py     # LangGraph agent: Retrieve → Generate → Critic loop
│   │   └── server.py          # FastAPI server: WebSockets + Semantic Cache
│   ├── data/
│   │   └── corpus.json        # Auto-generated BM25 keyword index
│   ├── docs/
│   │   └── vespa_docs.txt     # Source documentation files (add your own here)
│   ├── Dockerfile
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   ├── app/
│   │   ├── layout.tsx
│   │   ├── page.tsx
│   │   └── globals.css
│   ├── components/
│   │   └── ChatInterface.tsx
│   ├── hooks/
│   │   └── useChat.ts
│   └── package.json
└── docker-compose.yml
```

---

## Getting Started

### Prerequisites

- Docker & Docker Compose
- An [OpenAI API key](https://platform.openai.com)
- A [Pinecone API key](https://www.pinecone.io) with an index named `vespa-docs` (`1536` dimensions, cosine similarity)

### 1. Clone & Configure

```bash
git clone https://github.com/your-username/vespa-ai-assistant.git
cd vespa-ai-assistant
cp backend/.env.example backend/.env
```

Open `backend/.env` and fill in your credentials:

```env
OPENAI_API_KEY=sk-...
PINECONE_API_KEY=...
PINECONE_INDEX_NAME=vespa-docs

NEO4J_URI=bolt://neo4j:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your-password
```

### 2. Launch the Full Stack

```bash
docker-compose up --build
```

This starts three services:

| Service | URL | Description |
|---|---|---|
| **Backend API** | `http://localhost:8000` | FastAPI + WebSocket server |
| **Frontend UI** | `http://localhost:3000` | Next.js chat interface |
| **Neo4j Browser** | `http://localhost:7474` | Graph database UI |
| **Phoenix Traces** | `http://localhost:6006` | Agent observability dashboard |

### 3. Ingest Your Documentation

Place `.txt` or `.md` documentation files in `backend/docs/`, then run:

```bash
docker exec -it vespa-app python run_ingestion.py
```

Ingestion will populate Neo4j with concept nodes and relationships, upsert vectors into Pinecone, and generate `backend/data/corpus.json` for BM25 search. Once complete, the assistant is ready to query.

### 4. Start Asking Questions

Open `http://localhost:3000` and ask questions like:

> *"How does Vespa handle approximate nearest neighbor search with HNSW?"*
> 
> *"What is the difference between a rank-profile and a ranking expression?"*
> 
> *"How should I configure BM25 for a hybrid retrieval use case?"*

---

## Configuration

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | — | Required. OpenAI API key. |
| `PINECONE_API_KEY` | — | Required. Pinecone API key. |
| `PINECONE_INDEX_NAME` | `vespa-docs` | Name of your Pinecone index. |
| `NEO4J_URI` | `bolt://localhost:7687` | Neo4j Bolt connection URI. |
| `NEO4J_USER` | `neo4j` | Neo4j username. |
| `NEO4J_PASSWORD` | `password` | Neo4j password. |
| `ENABLE_PHOENIX` | `true` | Set to `false` to disable observability tracing. |
| `SEMANTIC_CACHE_THRESHOLD` | `0.92` | Cosine similarity threshold for cache hits. |
| `NEXT_PUBLIC_WS_URL` | `ws://localhost:8000/ws/chat` | WebSocket URL for the frontend to connect to. |

---

## How the Critic Loop Works

The Critic is the core reliability mechanism. After every generated response, DeepEval runs two checks:

```
Generated Answer
       │
       ▼
FaithfulnessMetric (threshold: 0.7)
  FAIL → "retry_generation": rewrite answer without hallucinated claims
  PASS ↓
ContextualRelevancyMetric (threshold: 0.6)
  FAIL → "retry_retrieval": rewrite search query with more specific terms
  PASS ↓
Approved → stream to client
```

The agent tracks separate failure histories for retrieval and generation to prevent the system from cycling between the same failed states. After 3 total retries, it returns a transparent failure message rather than a low-confidence answer.

---

## License

MIT — see [LICENSE](LICENSE) for details.

---

<div align="center">
Built with LangGraph, Neo4j, Pinecone, and GPT-4 · <a href="https://docs.vespa.ai">Vespa.ai Docs</a>
</div>