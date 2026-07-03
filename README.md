# LLM Data Pipeline for Business Insights

An on-demand pipeline that ingests weekly e-commerce sales data, aggregates it into business metrics with PySpark + SQL, and uses an LLM (Groq/Llama 3.3) grounded with **hybrid RAG** — internal historical insights (Chroma) + live external market context (Tavily web search) — to generate a structured business insight. Served through a FastAPI web app with a styled UI.

```
Upload CSV + pick a week
        ↓
Ingest (pandas → parquet)
        ↓
Transform (PySpark: clean, dedupe, derive year_week)
        ↓
Aggregate (Spark SQL: revenue, region, category, WoW % change)
        ↓
Retrieve context:
  - Internal RAG (Chroma) → similar past weeks
  - Web RAG (Tavily)      → seasonal/market context
        ↓
LLM (Groq / Llama 3.3) → structured JSON insight
        ↓
Rendered in the FastAPI UI
```

## Tech stack
PySpark · Spark SQL · Groq (Llama 3.3) · ChromaDB · Sentence-Transformers · Tavily · FastAPI · Jinja2

## Setup

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Create `.env`:
```
GROQ_API_KEY=your_key_here
TAVILY_API_KEY=your_key_here
```

## Run

```bash
uvicorn src.app:app --reload --reload-dir src --port 8000
```
Open `http://127.0.0.1:8000`, upload the sales CSV, pick a week, and generate an insight.

Dataset used: [E-Commerce Sales (Kaggle)](https://www.kaggle.com/datasets/prince7489/e-commerce-sales)

## Design notes

- **PySpark** over pandas: written to scale to distributed processing even though this dataset is small.
- **Hybrid RAG**: internal insights ground the model in this business's own history; web search adds general market context, explicitly hedged in the prompt ("coincides with," never "caused by") since it isn't specific to this business.
- **On-demand UI instead of a scheduled job**: chosen because the target use case is a user uploading data and asking about a specific week, not a fixed daily report.

## Possible extensions
- Incremental ingestion via a watermark pattern (prototyped in `src/incremental_ingest.py`)
- Scheduled/batch mode via Airflow, for recurring automated reports
- Hosted vector DB (Pinecone/pgvector) and real data warehouse for multi-user production use
