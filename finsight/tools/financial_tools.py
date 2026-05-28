"""
FinSight — Financial Tools
5 LangChain @tool functions: stock lookup, ratios, news, SEC filings, portfolio risk
No API keys required — uses yFinance + SEC EDGAR public APIs
"""

import json
import requests
import numpy as np
import pandas as pd
from langchain_core.tools import tool


# ── 1. Live Stock Lookup ─────────────────────────────────────────────────────

@tool
def live_stock_lookup(ticker: str) -> str:
    """
    Fetch real-time stock market data for a given ticker symbol.
    Input: ticker symbol e.g. 'AAPL', 'TSLA', 'MSFT'
    Returns: current price, change, market cap, volume, 52-week range, sector.
    """
    try:
        import yfinance as yf
        stock = yf.Ticker(ticker.upper())
        info = stock.info

        price = info.get("currentPrice") or info.get("regularMarketPrice", "N/A")
        prev_close = info.get("previousClose", 0)
        change = round(price - prev_close, 2) if price != "N/A" and prev_close else "N/A"
        pct_change = round((change / prev_close) * 100, 2) if change != "N/A" and prev_close else "N/A"

        return json.dumps({
            "ticker": ticker.upper(),
            "current_price": price,
            "previous_close": prev_close,
            "change": change,
            "pct_change": f"{pct_change}%",
            "market_cap": info.get("marketCap", "N/A"),
            "volume": info.get("volume", "N/A"),
            "avg_volume": info.get("averageVolume", "N/A"),
            "52_week_high": info.get("fiftyTwoWeekHigh", "N/A"),
            "52_week_low": info.get("fiftyTwoWeekLow", "N/A"),
            "sector": info.get("sector", "N/A"),
            "industry": info.get("industry", "N/A"),
            "company_name": info.get("longName", ticker.upper()),
        }, indent=2)

    except Exception as e:
        return json.dumps({"error": str(e), "ticker": ticker})


# ── 2. Financial Ratio Calculator ────────────────────────────────────────────

@tool
def financial_ratio_calculator(ticker: str) -> str:
    """
    Calculate comprehensive financial ratios for a stock.
    Input: ticker symbol e.g. 'AAPL'
    Returns: valuation ratios, profitability metrics, liquidity ratios, growth rates.
    """
    try:
        import yfinance as yf
        stock = yf.Ticker(ticker.upper())
        info = stock.info

        return json.dumps({
            "ticker": ticker.upper(),
            "company": info.get("longName", "N/A"),
            "valuation": {
                "pe_ratio": info.get("trailingPE", "N/A"),
                "forward_pe": info.get("forwardPE", "N/A"),
                "peg_ratio": info.get("pegRatio", "N/A"),
                "price_to_book": info.get("priceToBook", "N/A"),
                "price_to_sales": info.get("priceToSalesTrailing12Months", "N/A"),
                "ev_to_ebitda": info.get("enterpriseToEbitda", "N/A"),
                "ev_to_revenue": info.get("enterpriseToRevenue", "N/A"),
            },
            "profitability": {
                "gross_margin": info.get("grossMargins", "N/A"),
                "operating_margin": info.get("operatingMargins", "N/A"),
                "net_margin": info.get("profitMargins", "N/A"),
                "roe": info.get("returnOnEquity", "N/A"),
                "roa": info.get("returnOnAssets", "N/A"),
            },
            "liquidity": {
                "current_ratio": info.get("currentRatio", "N/A"),
                "quick_ratio": info.get("quickRatio", "N/A"),
                "debt_to_equity": info.get("debtToEquity", "N/A"),
                "free_cash_flow": info.get("freeCashflow", "N/A"),
            },
            "growth": {
                "revenue_growth_yoy": info.get("revenueGrowth", "N/A"),
                "earnings_growth_yoy": info.get("earningsGrowth", "N/A"),
                "earnings_quarterly_growth": info.get("earningsQuarterlyGrowth", "N/A"),
            },
        }, indent=2)

    except Exception as e:
        return json.dumps({"error": str(e), "ticker": ticker})


# ── 3. News Fetcher ──────────────────────────────────────────────────────────

@tool
def news_fetcher(query: str) -> str:
    """
    Fetch recent financial news for a company or topic.
    Input: company name or ticker e.g. 'NVIDIA' or 'Apple stock'
    Returns: up to 8 recent news articles with title, publisher, date, summary.
    """
    try:
        import yfinance as yf

        # Try as ticker first, then as search query
        ticker = query.upper().split()[0]
        stock = yf.Ticker(ticker)
        news = stock.news

        if not news:
            return json.dumps({"message": f"No news found for '{query}'", "articles": []})

        articles = []
        for item in news[:8]:
            articles.append({
                "title": item.get("title", "N/A"),
                "publisher": item.get("publisher", "N/A"),
                "published": item.get("providerPublishTime", "N/A"),
                "summary": item.get("summary", item.get("title", "N/A")),
                "link": item.get("link", "N/A"),
            })

        return json.dumps({"query": query, "article_count": len(articles), "articles": articles}, indent=2)

    except Exception as e:
        return json.dumps({"error": str(e), "query": query})


# ── 4. SEC Filing Retriever ──────────────────────────────────────────────────

@tool
def sec_filing_retriever(ticker: str, filing_type: str = "10-K") -> str:
    """
    Fetch recent SEC filings metadata from SEC EDGAR for a company.
    Input: ticker symbol e.g. 'AAPL', filing_type: '10-K', '10-Q', or '8-K'
    Returns: filing dates, accession numbers, and document URLs.
    """
    try:
        headers = {"User-Agent": "FinSight palakkesarvani@example.com"}

        # Get CIK from ticker
        search_url = f"https://efts.sec.gov/LATEST/search-index?q=%22{ticker.upper()}%22&dateRange=custom&startdt=2020-01-01&forms={filing_type}"
        cik_url = f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&ticker={ticker.upper()}&type={filing_type}&dateb=&owner=include&count=5&search_text=&output=atom"

        # Use EDGAR company search API
        company_url = f"https://efts.sec.gov/LATEST/search-index?q=%22{ticker.upper()}%22&forms={filing_type}&dateRange=custom&startdt=2022-01-01"
        edgar_search = f"https://efts.sec.gov/LATEST/search-index?q={ticker.upper()}&forms={filing_type}"

        # Direct EDGAR submissions API
        cik_lookup = requests.get(
            f"https://efts.sec.gov/LATEST/search-index?q=%22{ticker}%22&forms={filing_type}",
            headers=headers, timeout=10
        )

        # Use the submissions endpoint
        ticker_url = f"https://data.sec.gov/submissions/CIK{str(0).zfill(10)}.json"

        # Search for company CIK
        search = requests.get(
            f"https://efts.sec.gov/LATEST/search-index?q=%22{ticker.upper()}%22&forms={filing_type}",
            headers=headers, timeout=10
        )

        # Better approach: use company facts
        company_search = requests.get(
            f"https://efts.sec.gov/LATEST/search-index?q={ticker.upper()}&forms={filing_type}&dateRange=custom&startdt=2023-01-01",
            headers=headers, timeout=10
        )

        # Use EDGAR full-text search
        edgar_url = f"https://efts.sec.gov/LATEST/search-index?q=%22{ticker.upper()}%22&forms={filing_type}"
        r = requests.get(
            f"https://efts.sec.gov/LATEST/search-index?q={ticker.upper()}&forms={filing_type}",
            headers=headers, timeout=10
        )

        if r.status_code == 200:
            data = r.json()
            hits = data.get("hits", {}).get("hits", [])

            filings = []
            for hit in hits[:5]:
                src = hit.get("_source", {})
                filings.append({
                    "company": src.get("entity_name", "N/A"),
                    "filing_type": src.get("file_type", filing_type),
                    "filed_date": src.get("file_date", "N/A"),
                    "period": src.get("period_of_report", "N/A"),
                    "accession": src.get("file_num", "N/A"),
                    "url": f"https://www.sec.gov/Archives/edgar/data/{src.get('entity_id','')}/{src.get('file_date','').replace('-','')}",
                })

            return json.dumps({
                "ticker": ticker.upper(),
                "filing_type": filing_type,
                "filings_found": len(filings),
                "filings": filings,
            }, indent=2)

        return json.dumps({"ticker": ticker, "filing_type": filing_type, "message": "Could not retrieve filings at this time. Try again shortly.", "filings": []})

    except Exception as e:
        return json.dumps({"error": str(e), "ticker": ticker})


# ── 5. Portfolio Risk Scorer ─────────────────────────────────────────────────

@tool
def portfolio_risk_scorer(portfolio_json: str) -> str:
    """
    Analyze portfolio risk using 1-year historical price data.
    Input: JSON string like '[{"ticker": "AAPL", "weight": 0.4}, {"ticker": "MSFT", "weight": 0.6}]'
    Returns: volatility, Sharpe ratio, beta, concentration score, correlation matrix, risk warnings.
    """
    try:
        import yfinance as yf

        portfolio = json.loads(portfolio_json)
        tickers = [p["ticker"].upper() for p in portfolio]
        weights = np.array([p["weight"] for p in portfolio])

        # Normalize weights
        weights = weights / weights.sum()

        # Download 1 year of data
        data = yf.download(tickers, period="1y", auto_adjust=True)["Close"]
        if isinstance(data, pd.Series):
            data = data.to_frame(name=tickers[0])

        returns = data.pct_change().dropna()

        # Portfolio metrics
        port_returns = returns.dot(weights)
        annual_vol = float(port_returns.std() * np.sqrt(252))
        annual_return = float(port_returns.mean() * 252)
        sharpe = round(annual_return / annual_vol, 3) if annual_vol > 0 else 0

        # Beta vs SPY
        spy = yf.download("SPY", period="1y", auto_adjust=True)["Close"].pct_change().dropna()
        aligned = pd.concat([port_returns, spy], axis=1).dropna()
        if len(aligned) > 10:
            cov = np.cov(aligned.iloc[:, 0], aligned.iloc[:, 1])
            beta = round(float(cov[0, 1] / cov[1, 1]), 3)
        else:
            beta = "N/A"

        # Individual betas
        individual_betas = {}
        for ticker in tickers:
            try:
                aligned_ind = pd.concat([returns[ticker], spy], axis=1).dropna()
                cov_ind = np.cov(aligned_ind.iloc[:, 0], aligned_ind.iloc[:, 1])
                individual_betas[ticker] = round(float(cov_ind[0, 1] / cov_ind[1, 1]), 3)
            except:
                individual_betas[ticker] = "N/A"

        # HHI concentration
        hhi = float(np.sum(weights ** 2))

        # Correlation matrix
        corr = returns.corr().round(3).to_dict()

        # Risk level
        if annual_vol < 0.15:
            risk_level = "LOW"
        elif annual_vol < 0.25:
            risk_level = "MODERATE"
        elif annual_vol < 0.40:
            risk_level = "HIGH"
        else:
            risk_level = "VERY HIGH"

        # Warnings
        warnings = []
        if hhi > 0.5:
            warnings.append("⚠️ High concentration risk — consider diversifying")
        if annual_vol > 0.30:
            warnings.append("⚠️ High volatility portfolio")
        if isinstance(beta, float) and beta > 1.5:
            warnings.append("⚠️ High market sensitivity (beta > 1.5)")
        if len(tickers) < 5:
            warnings.append("💡 Consider adding more positions for better diversification")

        return json.dumps({
            "portfolio": [{"ticker": t, "weight": round(float(w), 3)} for t, w in zip(tickers, weights)],
            "risk_level": risk_level,
            "annual_volatility": f"{round(annual_vol * 100, 2)}%",
            "expected_annual_return": f"{round(annual_return * 100, 2)}%",
            "sharpe_ratio": sharpe,
            "portfolio_beta": beta,
            "hhi_concentration": round(hhi, 4),
            "individual_betas": individual_betas,
            "correlation_matrix": corr,
            "warnings": warnings,
        }, indent=2)

    except Exception as e:
        return json.dumps({"error": str(e)})


# ── Tool Registry ────────────────────────────────────────────────────────────

ALL_TOOLS = [
    live_stock_lookup,
    financial_ratio_calculator,
    news_fetcher,
    sec_filing_retriever,
    portfolio_risk_scorer,
]
