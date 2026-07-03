"""
Web Context Retrieval (Hybrid RAG)
-------------------------------------
Adds a second retrieval source alongside the vector store: live web
search results. This gives the LLM access to real-world context (market
trends, holidays, industry news) that can't come from internal history
alone -- addressing the gap where the model could only ever correlate
internal numbers with other internal numbers, never explain an actual
external cause.

IMPORTANT: this dataset is synthetic, so web results won't literally be
"about" your fictional company. The LLM is told explicitly to treat this
as general market/seasonal context, not a confirmed cause -- this
distinction matters and should be reflected in the prompt (see
llm_insights.py).
"""

import os
from tavily import TavilyClient
from dotenv import load_dotenv

load_dotenv()

_client = None


def get_client():
    global _client
    if _client is None:
        api_key = os.getenv("TAVILY_API_KEY")
        if not api_key:
            raise ValueError("TAVILY_API_KEY not set in .env")
        _client = TavilyClient(api_key=api_key)
    return _client


def build_search_query(metrics: dict) -> str:
    week = metrics["current_week"]
    year, week_num = week.split("-W")
    direction = "decline" if metrics["revenue_change_pct"] < 0 else "growth"

    # Rough mapping of ISO week number to season, so the query actually
    # matches the time of year this week falls in.
    week_num = int(week_num)
    if week_num <= 8:
        season = "January"
    elif week_num <= 17:
        season = "spring"
    elif week_num <= 26:
        season = "summer"
    elif week_num <= 39:
        season = "fall"
    else:
        season = "holiday season"

    return f"e-commerce retail sales trends {season} {year} {direction}"


def search_web_context(metrics: dict, max_results: int = 3) -> list[str]:
    """Fetch a few summarized web results relevant to general market
    conditions around this period. Returns a list of short text snippets,
    or [] if the search fails or key is missing (fails gracefully -- web
    context is a nice-to-have, not a hard dependency of the pipeline)."""
    try:
        client = get_client()
        query = build_search_query(metrics)
        response = client.search(
            query=query,
            search_depth="basic",
            max_results=max_results,
        )
        snippets = []
        for result in response.get("results", []):
            title = result.get("title", "")
            content = result.get("content", "")[:300]  # keep it short
            snippets.append(f"{title}: {content}")
        return snippets
    except Exception as e:
        print(f"(Web search skipped: {e})")
        return []


if __name__ == "__main__":
    import json
    with open("data/processed/weekly_metrics.json") as f:
        metrics = json.load(f)

    query = build_search_query(metrics)
    print(f"Query: {query}\n")

    results = search_web_context(metrics)
    print(f"Got {len(results)} web results:\n")
    for r in results:
        print(f"- {r}\n")