# agents/graph.py
from langgraph.graph import StateGraph, START, END
from agents.schemas import State
from agents.nodes import audio_agent, knowledge_rag_agent, reasoning_llm_agent

def build_graph():
    b = StateGraph(State)
    b.add_node("audio", audio_agent)
    b.add_node("rag", knowledge_rag_agent)
    b.add_node("reasoning", reasoning_llm_agent)
    b.add_edge(START, "audio")
    b.add_edge("audio", "rag")
    b.add_edge("rag", "reasoning")
    b.add_edge("reasoning", END)
    return b.compile()

graph = build_graph()