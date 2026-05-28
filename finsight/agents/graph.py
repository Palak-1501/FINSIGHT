"""
FinSight — LangGraph Agent
5-node agentic graph: router → rag_retrieval → tool_agent → tool_node → synthesis
Uses Ollama (local LLM) — no API key required.
"""

from __future__ import annotations
import json
import re
from typing import TypedDict, Annotated, List, Any
import operator

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

from tools.financial_tools import ALL_TOOLS


# ── LLM Setup ────────────────────────────────────────────────────────────────

def get_llm(temperature: float = 0.0):
    """Return Ollama-backed LLM (runs 100% locally, no API key needed)."""
    return ChatOllama(model="llama3", temperature=temperature)


# ── State Definition ─────────────────────────────────────────────────────────

class AgentState(TypedDict):
    query: str
    query_type: str
    ticker: str
    rag_context: str
    messages: Annotated[List[Any], operator.add]
    final_answer: str
    iteration_count: int


# ── Node 1: Router ───────────────────────────────────────────────────────────

def router_node(state: AgentState) -> AgentState:
    """Classify query into a category and extract ticker if present."""
    query = state["query"].lower()

    # Detect ticker (1-5 uppercase letters, common patterns)
    ticker_match = re.findall(r'\b([A-Z]{1,5})\b', state["query"])
    common_words = {"I", "A", "AT", "BE", "BY", "DO", "GO", "IF", "IN", "IS", "IT",
                    "ME", "MY", "NO", "OF", "ON", "OR", "SO", "TO", "UP", "US", "WE"}
    ticker = next((t for t in ticker_match if t not in common_words), "")

    # Map keywords to query types
    if any(w in query for w in ["portfolio", "allocation", "diversif", "sharpe", "beta", "risk score"]):
        query_type = "portfolio"
    elif any(w in query for w in ["sec", "10-k", "10-q", "8-k", "filing", "edgar", "annual report"]):
        query_type = "sec_filing"
    elif any(w in query for w in ["news", "headline", "article", "recent update"]):
        query_type = "news"
    elif any(w in query for w in ["ratio", "p/e", "pe", "margin", "roe", "roa", "ebitda", "valuation"]):
        query_type = "ratios"
    elif any(w in query for w in ["price", "stock", "share", "market cap", "volume", "52-week"]):
        query_type = "stock"
    elif any(w in query for w in ["document", "filing content", "what does", "summarize", "risk factor"]):
        query_type = "rag"
    else:
        query_type = "general"

    return {**state, "query_type": query_type, "ticker": ticker}


# ── Node 2: RAG Retrieval ─────────────────────────────────────────────────────

def rag_retrieval_node(state: AgentState) -> AgentState:
    """If query needs document context, retrieve from ChromaDB."""
    if state["query_type"] not in ("rag", "sec_filing"):
        return {**state, "rag_context": ""}

    try:
        from rag.pipeline import retrieve
        chunks = retrieve(state["query"], ticker=state["ticker"] or None)
        context = "\n\n---\n\n".join(chunks) if chunks else ""
        return {**state, "rag_context": context}
    except Exception:
        return {**state, "rag_context": ""}


# ── Node 3: Tool Agent ────────────────────────────────────────────────────────

def tool_agent_node(state: AgentState) -> AgentState:
    """Decide which tool(s) to call based on query + context."""
    llm = get_llm(temperature=0.0)
    llm_with_tools = llm.bind_tools(ALL_TOOLS)

    system_prompt = f"""You are FinSight, an expert financial research analyst.
Query type detected: {state['query_type']}
Ticker detected: {state['ticker'] or 'none'}

{"RAG Context from SEC filings:\\n" + state['rag_context'] if state['rag_context'] else ""}

You have access to these tools:
- live_stock_lookup: get current stock price and market data
- financial_ratio_calculator: get P/E, margins, ROE and other ratios
- news_fetcher: get recent news articles
- sec_filing_retriever: get SEC filing metadata from EDGAR
- portfolio_risk_scorer: analyze portfolio risk (input must be JSON string)

Call the most relevant tool(s) for the user's query. Be precise."""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=state["query"])
    ]

    response = llm_with_tools.invoke(messages)
    return {**state, "messages": [response]}


# ── Node 4: Tool Executor ────────────────────────────────────────────────────

tool_node = ToolNode(ALL_TOOLS)


def tool_executor_node(state: AgentState) -> AgentState:
    """Execute the tool calls made by the agent."""
    last_message = state["messages"][-1]

    if not hasattr(last_message, "tool_calls") or not last_message.tool_calls:
        return state

    tool_results = tool_node.invoke({"messages": state["messages"]})
    new_messages = tool_results["messages"]

    return {
        **state,
        "messages": new_messages,
        "iteration_count": state.get("iteration_count", 0) + 1
    }


# ── Node 5: Synthesis ─────────────────────────────────────────────────────────

def synthesis_node(state: AgentState) -> AgentState:
    """Combine all tool outputs + RAG context into a coherent answer."""
    llm = get_llm(temperature=0.1)

    # Collect tool results
    tool_outputs = []
    for msg in state["messages"]:
        if isinstance(msg, ToolMessage):
            tool_outputs.append(f"Tool result:\n{msg.content}")

    tool_context = "\n\n".join(tool_outputs) if tool_outputs else "No tool results available."

    system = """You are FinSight, an expert financial research analyst.
Synthesize the tool results into a clear, well-structured, markdown-formatted answer.
Use headers, bullet points, and bold text where appropriate.
Always end with a brief disclaimer that this is for research purposes only."""

    user_prompt = f"""User query: {state['query']}

{f"SEC Document Context:{chr(10)}{state['rag_context']}{chr(10)}" if state['rag_context'] else ""}

Tool Results:
{tool_context}

Provide a comprehensive, well-formatted answer."""

    response = llm.invoke([
        SystemMessage(content=system),
        HumanMessage(content=user_prompt)
    ])

    return {**state, "final_answer": response.content}


# ── Routing Logic ─────────────────────────────────────────────────────────────

def should_continue_or_synthesize(state: AgentState) -> str:
    """After tool agent: execute tools or go straight to synthesis."""
    last = state["messages"][-1] if state["messages"] else None

    if last and hasattr(last, "tool_calls") and last.tool_calls:
        return "execute_tools"

    return "synthesize"


def after_tools(state: AgentState) -> str:
    """After tool execution: allow re-planning up to 5 iterations, then synthesize."""
    if state.get("iteration_count", 0) >= 5:
        return "synthesize"
    return "synthesize"  # Single-pass for speed with local LLM


# ── Build Graph ───────────────────────────────────────────────────────────────

def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("router", router_node)
    graph.add_node("rag_retrieval", rag_retrieval_node)
    graph.add_node("tool_agent", tool_agent_node)
    graph.add_node("tool_executor", tool_executor_node)
    graph.add_node("synthesis", synthesis_node)

    graph.set_entry_point("router")
    graph.add_edge("router", "rag_retrieval")
    graph.add_edge("rag_retrieval", "tool_agent")
    graph.add_conditional_edges(
        "tool_agent",
        should_continue_or_synthesize,
        {"execute_tools": "tool_executor", "synthesize": "synthesis"}
    )
    graph.add_conditional_edges(
        "tool_executor",
        after_tools,
        {"synthesize": "synthesis"}
    )
    graph.add_edge("synthesis", END)

    return graph.compile()


# ── Public Interface ──────────────────────────────────────────────────────────

_graph = None

def run_query(query: str) -> dict:
    """Run a financial query through the full agent graph."""
    global _graph
    if _graph is None:
        _graph = build_graph()

    initial_state: AgentState = {
        "query": query,
        "query_type": "",
        "ticker": "",
        "rag_context": "",
        "messages": [],
        "final_answer": "",
        "iteration_count": 0,
    }

    result = _graph.invoke(initial_state)
    return result
