import json
import chromadb
from chromadb.utils import embedding_functions

CHROMA_PATH = "data/processed/chroma_db"
COLLECTION_NAME = "business_insights"

_embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)


def get_collection():
    # TODO 1: PersistentClient writes the vector DB to disk at CHROMA_PATH,
    # so it survives between runs (not just in-memory for one script execution).
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=_embed_fn,
    )


def add_insight_to_store(metrics: dict, insight: dict):
    collection = get_collection()

    # TODO 2: one readable paragraph combining the key facts — this exact
    # text is what gets embedded, so it needs to contain everything worth
    # matching against later (numbers, direction of change, severity).
    doc_text = (
        f"Week {metrics['current_week']}: {insight['headline']} "
        f"{insight['explanation']} "
        f"Severity: {insight['severity']}. "
        f"Revenue change: {metrics['revenue_change_pct']}%. "
        f"Top region: {metrics['by_region'][0]['Region']}."
    )

    # TODO 3: unique id per week so re-running the same week overwrites
    # rather than duplicating (Chroma's add() upserts on matching id).
    doc_id = f"week_{metrics['current_week']}"

    collection.add(
        ids=[doc_id],
        documents=[doc_text],
        metadatas=[{
            "week": metrics["current_week"],
            "severity": insight["severity"],
            "revenue_change_pct": str(metrics["revenue_change_pct"]),
        }],
    )
    print(f"Added insight for {metrics['current_week']} to vector store.")
    print(f"Stored text: {doc_text}")


def retrieve_similar_insights(metrics: dict, k: int = 3) -> list[str]:
    collection = get_collection()

    # TODO 4: nothing to retrieve on the very first run ever
    if collection.count() == 0:
        return []

    # TODO 5: describe the CURRENT situation in the same "shape" of language
    # as what's stored, so semantic similarity search actually has something
    # comparable to match against.
    query_text = (
        f"Revenue change {metrics['revenue_change_pct']}%, "
        f"top region {metrics['by_region'][0]['Region']}, "
        f"top category {metrics['top_categories'][0]['Category']}."
    )

    # TODO 6: don't ask for more results than exist in the store yet
    n_results = min(k, collection.count())

    results = collection.query(query_texts=[query_text], n_results=n_results)
    return results["documents"][0] if results["documents"] else []


if __name__ == "__main__":
    # Quick manual test: add this week's real insight, then immediately
    # try retrieving — on a fresh store this will return [] since there's
    # only one entry and it doesn't match against itself meaningfully yet.
    with open("data/processed/weekly_metrics.json") as f:
        metrics = json.load(f)
    with open("data/processed/insight.json") as f:
        insight = json.load(f)

    add_insight_to_store(metrics, insight)

    similar = retrieve_similar_insights(metrics)
    print(f"\nRetrieved {len(similar)} similar past insights:")
    for s in similar:
        print(f"- {s}")