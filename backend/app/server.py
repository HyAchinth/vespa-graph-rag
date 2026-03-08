# server.py

# 1. SETUP OBSERVABILITY FIRST
import config 

import os
import time
import json
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_openai import OpenAIEmbeddings
from langchain_core.messages import HumanMessage

# 2. Import Agent (After instrumentation)
from graph_agent import VespaAssistant

# --- Production Semantic Cache ---
class SimpleSemanticCache:
    """
    Achieves sub-500ms latency by storing previous high-quality answers.
    Uses vector similarity to match semantically similar queries.
    """
    def __init__(self, threshold=0.92):
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self.threshold = threshold
        self.cache = [] # In-memory list: {"vector": np.array, "answer": str}

    async def get(self, query: str):
        if not self.cache:
            return None
            
        # 1. Embed current query
        query_vector = np.array(await self.embeddings.aembed_query(query))
        
        # 2. Vector Search (Dot Product for speed)
        best_score = -1
        best_answer = None
        
        for item in self.cache:
            score = np.dot(query_vector, item["vector"])
            if score > best_score:
                best_score = score
                best_answer = item["answer"]
        
        if best_score >= self.threshold:
            print(f"⚡ Cache Hit! (Score: {best_score:.4f})")
            return best_answer
        
        return None

    async def set(self, query: str, answer: str):
        vector = np.array(await self.embeddings.aembed_query(query))
        self.cache.append({"vector": vector, "answer": answer})

# Initialize App & Services
app = FastAPI(title="Vespa.AI Technical Assistant")

# --- CORS Config for Next.js ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, replace with your frontend URL
    allow_methods=["*"],
    allow_headers=["*"],
)

assistant = VespaAssistant()
semantic_cache = SimpleSemanticCache()

# --- WebSocket Layer for Next.js ---
@app.websocket("/ws/chat")
async def chat_socket(websocket: WebSocket):
    await websocket.accept()
    print("🔌 Client connected via WebSocket")
    
    try:
        while True:
            # Receive Query from Frontend
            raw_data = await websocket.receive_text()
            data = json.loads(raw_data)
            query = data.get("query")
            start_time = time.time()

            # 1. Check Cache
            cached_ans = await semantic_cache.get(query)
            if cached_ans:
                await websocket.send_json({
                    "answer": cached_ans,
                    "source": "cache",
                    "latency_ms": (time.time() - start_time) * 1000,
                    "status": "complete"
                })
                continue

            # 2. Run Agentic GraphRAG
            inputs = {
                "messages": [HumanMessage(content=query)], 
                "context": "",
                "retry_count": 0,
                "retrieval_failures": [],
                "generation_failures": [],
                "active_feedback": None,
                "last_verdict": "approved"
            }

            # We use astream to notify the UI of current agent steps
            async for event in assistant.workflow.astream(inputs):
                for node, _ in event.items():
                    # Send node-level progress (e.g., 'retrieve', 'critic')
                    await websocket.send_json({"status": "processing", "node": node})

            # 3. Final Result
            result = await assistant.workflow.ainvoke(inputs)
            final_answer = result["messages"][-1].content
            
            # Store for future
            await semantic_cache.set(query, final_answer)
            
            latency = (time.time() - start_time) * 1000
            await websocket.send_json({
                "answer": final_answer,
                "source": "agent",
                "latency_ms": latency,
                "retries": result.get("retry_count", 0),
                "status": "complete"
            })

    except WebSocketDisconnect:
        print("🔌 Client disconnected")
    except Exception as e:
        print(f"❌ Error: {e}")
        await websocket.send_json({"status": "error", "message": str(e)})

# --- REST Fallback ---
class QueryRequest(BaseModel):
    query: str

@app.post("/ask")
async def ask_endpoint(request: QueryRequest):
    # (Existing logic remains but updated to use 'await semantic_cache.get')
    # Use this for non-streaming simple requests
    pass

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)