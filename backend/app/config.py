import os
from pathlib import Path
from dotenv import load_dotenv
import phoenix as px
from phoenix.trace.langchain import LangChainInstrumentor
from phoenix.trace.llama_index import LlamaIndexInstrumentor

# 1. Load Environment Variables
# Ensures local .env file is read before initializing connections
load_dotenv()

# --- Core API Keys ---
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "vespa-docs")

# --- Database Connections ---
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")
NEO4J_AUTH = (NEO4J_USER, NEO4J_PASSWORD)

# --- BM25 & Data Paths ---
# Ensures the code knows where to find the local keyword index
BASE_DIR = Path(__file__).resolve().parent.parent
CORPUS_PATH = os.path.join(BASE_DIR, "data", "corpus.json")

# --- Server & WebSocket Settings ---
# Tuned for the <500ms latency requirement
WS_HOST = os.getenv("WS_HOST", "0.0.0.0")
WS_PORT = int(os.getenv("WS_PORT", 8000))
SEMANTIC_CACHE_THRESHOLD = 0.92  # Slightly higher for production precision

def setup_observability():
    """
    Launches Arize Phoenix for trace-level observability.
    Captures latency, token usage, and agent reasoning steps.
    """
    # Check if we are in production or local; might want to disable UI in prod
    ENABLE_PHOENIX = os.getenv("ENABLE_PHOENIX", "true").lower() == "true"
    
    if not ENABLE_PHOENIX:
        print("ℹ️ Phoenix tracing is disabled via environment.")
        return

    try:
        # 1. Launch/Connect to Phoenix UI
        # In a deployed environment, you'd likely point to a remote collector
        session = px.launch_app()
        
        # 2. Instrument LangChain (Captures LangGraph Agent & Tools)
        LangChainInstrumentor().instrument()
        
        # 3. Instrument LlamaIndex (Captures GraphRAGRetriever & Node Parsing)
        LlamaIndexInstrumentor().instrument()
        
        print(f"🚀 Phoenix Observability UI launched at: {session.url}")
    except Exception as e:
        # Graceful fail so the server still starts even if tracing fails
        print(f"⚠️ Phoenix launch failed (running without tracing): {e}")

# This ensures that whenever 'import config' happens, the system is instrumented
# and ready for the first request.
setup_observability()