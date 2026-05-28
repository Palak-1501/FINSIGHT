# 💹 FinSight — Agentic Financial Research Analyst

> A LangGraph multi-agent system that autonomously researches stocks, SEC filings, financial ratios, news, and portfolio risk — powered entirely by a local LLM (Ollama). No API keys required.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.1%2B-green)](https://github.com/langchain-ai/langgraph)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-red)](https://streamlit.io)
[![Ollama](https://img.shields.io/badge/Ollama-llama3-purple)](https://ollama.com)
[![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-orange)](https://www.trychroma.com)

---

## 🚀 Overview

FinSight is a production-grade agentic AI system built with **LangGraph** and **Ollama (Llama 3)** that acts as your personal financial research analyst. Ask it anything about:

- 📈 **Live stock prices** and market data
- 📊 **Financial ratios** — P/E, P/B, EV/EBITDA, ROE, margins
- 📰 **Recent news** for any company or topic
- 📄 **SEC filings** — 10-K, 10-Q, 8-K links from EDGAR
- 🧮 **Portfolio risk scoring** — beta, Sharpe ratio, volatility, diversification
- 🔍 **RAG over indexed SEC documents** — ask deep questions about filed documents

---

## 🏗️ Architecture

```
User Query
    │
    ▼
Router Node  ──── classifies query type + extracts ticker
    │
    ▼
RAG Retrieval  ── fetches relevant SEC doc chunks from ChromaDB (if needed)
    │
    ▼
Tool Agent  ────── Ollama llama3 decides which tool(s) to call
    │
    ▼
Tool Executor  ─── runs yFinance / SEC EDGAR tools
    │
    ▼
Synthesis Node ─── Ollama llama3 formats final answer
    │
    ▼
Streamlit UI
```

### Agent Node Summary

| Step | Node | What it does |
|------|------|--------------|
| 1 | **Router** | Classifies query as `stock`, `ratios`, `news`, `sec_filing`, `portfolio`, `rag`, or `general` |
| 2 | **RAG Retrieval** | If query needs document context, fetches top-5 chunks from ChromaDB |
| 3 | **Tool Agent** | Decides which tool(s) to call based on query + context |
| 4 | **Tool Executor** | Executes the tool calls (yFinance, SEC EDGAR) |
| 5 | **Synthesis** | Combines tool outputs + RAG context into a coherent answer |

---

## 🛠️ Tech Stack

| Category | Technology |
|---|---|
| LLM | Ollama — Llama 3 (local, free, no API key) |
| Orchestration | LangChain + LangGraph |
| Vector Store | ChromaDB |
| Embeddings | SentenceTransformers (all-MiniLM-L6-v2) |
| Market Data | yFinance |
| SEC Filings | SEC EDGAR Public API |
| UI | Streamlit |

---

## 📁 Project Structure

```
finsight/
├── app.py                      # Streamlit UI — dark theme, chat interface
├── agents/
│   ├── __init__.py
│   └── graph.py                # LangGraph 5-node agent graph
├── tools/
│   ├── __init__.py
│   └── financial_tools.py      # 5 LangChain @tool functions
├── rag/
│   ├── __init__.py
│   └── pipeline.py             # ChromaDB ingestion + retrieval
├── chroma_db/                  # Auto-created on first ingest
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com/download) installed

### Step 1 — Install Ollama and pull Llama 3

Download from https://ollama.com/download, then run:

```bash
ollama pull llama3
```

Verify it works:
```bash
ollama run llama3
```

### Step 2 — Clone the repository

```bash
git clone https://github.com/Palak-1501/FINSIGHT.git
cd FINSIGHT
```

### Step 3 — Create virtual environment

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 4 — Install dependencies

```bash
pip install langchain langchain-ollama langchain-community langgraph
pip install chromadb sentence-transformers
pip install streamlit plotly
pip install pandas numpy requests beautifulsoup4 yfinance
pip install python-dotenv tiktoken
```

### Step 5 — Run the app

Make sure Ollama is running, then:

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## 💬 Usage Guide

### Basic Queries

Type any financial question in the chat box:

```
What is Apple's current stock price?
What is Tesla's P/E ratio and gross margin?
Fetch the latest news for NVIDIA
Compare debt-to-equity ratios of AAPL and MSFT
What SEC filings are available for Amazon?
```

### Portfolio Risk Analysis

```
Score a portfolio: AAPL 40%, MSFT 30%, GOOGL 30%
Analyze my portfolio risk: TSLA 50%, NVDA 25%, AMZN 25%
```

Returns: annual volatility, Sharpe ratio, beta, HHI concentration score, individual stock betas, and risk warnings.

### SEC Filing RAG (Deep Document Research)

1. Enter a ticker in the sidebar (e.g. `AAPL`)
2. Select filing type (`10-K` for annual, `10-Q` for quarterly)
3. Click **⬇ Ingest Filings**
4. Then ask:

```
What are Apple's main risk factors?
Summarize Microsoft's liquidity position from their latest filing
```

---

## 🔧 Tools Reference

| Tool | What it does |
|---|---|
| `live_stock_lookup` | Current price, market cap, 52-week range, sector |
| `financial_ratio_calculator` | P/E, margins, ROE, ROA, EV/EBITDA |
| `news_fetcher` | Recent news via yFinance |
| `sec_filing_retriever` | SEC EDGAR filing metadata |
| `portfolio_risk_scorer` | Volatility, Sharpe, beta, correlation |

---

## ❗ Disclaimer

FinSight is for **research and educational purposes only**. All outputs are provided as-is and do not constitute financial advice. Always consult a qualified financial advisor before making investment decisions.

---

## 👤 Author

**Palak Kesarvani**

[![GitHub](https://img.shields.io/badge/GitHub-Palak--1501-181717?style=for-the-badge&logo=github)](https://github.com/Palak-1501)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Palak%20Kesarvani-0A66C2?style=for-the-badge&logo=linkedin)](https://www.linkedin.com/in/palakkesarvani/)
