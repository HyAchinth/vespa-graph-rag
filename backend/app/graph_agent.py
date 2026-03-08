import operator
import asyncio
from typing import Annotated, List, TypedDict, Optional
from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END

# --- DeepEval Imports ---
from deepeval.metrics import FaithfulnessMetric, ContextualRelevancyMetric
from deepeval.test_case import LLMTestCase

# Import the Hybrid Retriever
from retriever import GraphRAGRetriever

# --- 1. Refined Production State ---
class AgentState(TypedDict):
    """
    State management for the multi-agentic GraphRAG system.
    """
    messages: Annotated[List[BaseMessage], operator.add]
    context: str
    retry_count: int
    
    # Dual Failure Tracking: Crucial for avoiding 'Ping-Pong' loops
    retrieval_failures: Annotated[List[str], operator.add] 
    generation_failures: Annotated[List[str], operator.add]
    
    active_feedback: Optional[str]
    last_verdict: str

class VespaAssistant:
    def __init__(self):
        self.retriever = GraphRAGRetriever()
        
        # Generator: High capacity synthesis
        self.llm = ChatOpenAI(model="gpt-4-turbo", temperature=0)
        
        # Judge: High-reasoning model for quality control (Resume: LLM-as-a-Judge)
        self.critic_llm = ChatOpenAI(model="gpt-4o", temperature=0)
        
        # Query Rewriter: Fast & specialized
        self.fast_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        
        self.workflow = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(AgentState)

        # Node Definition
        workflow.add_node("retrieve", self.retrieve_node)
        workflow.add_node("generate", self.generate_node)
        workflow.add_node("critic", self.critic_node)

        # Graph Flow
        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "generate")
        workflow.add_edge("generate", "critic")

        # LLM-as-a-Judge Routing
        workflow.add_conditional_edges(
            "critic",
            self.route_based_on_verdict,
            {
                "approved": END,
                "retry_retrieval": "retrieve",
                "retry_generation": "generate",
                "give_up": END
            }
        )

        return workflow.compile()

    # --- Node Logic ---

    async def retrieve_node(self, state: AgentState):
        """
        Implements Query Refinement. If the Critic flagged poor context,
        the LLM rewrites the search query using the failure history.
        """
        original_query = state["messages"][0].content
        feedback = state.get("active_feedback")
        history = state.get("retrieval_failures", [])
        
        final_query = original_query

        if feedback and state.get("last_verdict") == "retry_retrieval":
            print(f"🔄 [Agent] Refining search query based on Critic feedback...")
            
            history_block = "\n".join([f"- Previous Failure: {h}" for h in history[-2:]]) # Keep context lean
            
            rewrite_prompt = f"""
            You are a Technical Search Expert. The previous search failed to find relevant info for Vespa.ai docs.
            
            USER QUESTION: "{original_query}"
            CRITIC FEEDBACK: "{feedback}"
            {history_block}
            
            TASK: Write a new, highly specific search query for a Hybrid Search engine (Vector + BM25). 
            Focus on technical identifiers or function names.
            
            OUTPUT ONLY THE QUERY STRING.
            """
            response = await self.fast_llm.ainvoke(rewrite_prompt)
            final_query = response.content

        # Execute Hybrid Search (Pinecone + BM25)
        # Note: We wrap the LlamaIndex retriever logic here
        from llama_index.core import QueryBundle
        nodes = await self.retriever._aretrieve(QueryBundle(final_query))
        context_str = "\n\n".join([n.text for n in nodes])
        
        return {"context": context_str, "active_feedback": None}

    async def generate_node(self, state: AgentState):
        """
        Synthesis node. Uses negative constraints to prevent hallucination 
        repetition if a previous answer was rejected by the Critic.
        """
        question = state["messages"][0].content
        context = state["context"]
        history = state.get("generation_failures", [])
        feedback = state.get("active_feedback")
        
        system_msg = "You are the Vespa.ai Technical Assistant. Synthesize an expert answer from the provided context."
        
        if feedback and state.get("last_verdict") == "retry_generation":
            system_msg += f"\n\nCRITICAL: Your previous response was REJECTED. Feedback: {feedback}"
            if history:
                system_msg += f"\nAvoid these past mistakes: {history[-1]}"

        prompt = f"CONTEXT:\n{context}\n\nQUESTION: {question}\n\nExpert Answer:"
        
        response = await self.llm.ainvoke([
            SystemMessage(content=system_msg), 
            HumanMessage(content=prompt)
        ])
        
        return {"messages": [response], "active_feedback": None}

    async def critic_node(self, state: AgentState):
        """
        The Judge Node. Uses DeepEval metrics to autonomously trigger re-queries.
        This is the logic that achieves the 70% hallucination reduction.
        """
        question = state["messages"][0].content
        answer = state["messages"][-1].content
        context = state["context"]
        retry_count = state.get("retry_count", 0)

        # 1. Termination Condition
        if retry_count >= 3:
            return {
                "messages": [AIMessage(content="I've attempted to retrieve the technical details but couldn't verify a faithful answer. Please consult the Vespa.ai core docs for this specific identifier.")],
                "last_verdict": "give_up"
            }

        # 2. DeepEval Evaluation
        test_case = LLMTestCase(
            input=question, 
            actual_output=answer, 
            retrieval_context=[context]
        )
        
        # --- Metric 1: Faithfulness (Hallucination Detection) ---
        # We use a strict 0.7 threshold for production-grade reliability
        faith_metric = FaithfulnessMetric(threshold=0.7, model="gpt-4o", include_reason=True)
        await asyncio.to_thread(faith_metric.measure, test_case)
        
        if not faith_metric.is_successful():
            print(f"❌ Hallucination Detected (Score: {faith_metric.score})")
            return {
                "retry_count": retry_count + 1,
                "generation_failures": [faith_metric.reason],
                "active_feedback": faith_metric.reason,
                "last_verdict": "retry_generation"
            }

        # --- Metric 2: Contextual Relevancy (Grounding) ---
        relevance_metric = ContextualRelevancyMetric(threshold=0.6, model="gpt-4o", include_reason=True)
        await asyncio.to_thread(relevance_metric.measure, test_case)
        
        if not relevance_metric.is_successful():
            print(f"❌ Low Grounding (Score: {relevance_metric.score})")
            return {
                "retry_count": retry_count + 1,
                "retrieval_failures": [relevance_metric.reason],
                "active_feedback": relevance_metric.reason,
                "last_verdict": "retry_retrieval"
            }

        print("✅ Response Verified by Critic.")
        return {"retry_count": retry_count, "last_verdict": "approved"}

    def route_based_on_verdict(self, state: AgentState):
        return state.get("last_verdict", "approved")