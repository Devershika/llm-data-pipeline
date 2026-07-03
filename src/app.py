"""
FastAPI app: on-demand version of the pipeline, with a real UI.
--------------------------------------------------------------------
Run with:  uvicorn src.app:app --reload --reload-dir src --port 8000
Then open: http://127.0.0.1:8000
"""

import os
import sys
import shutil
import datetime
import json

from fastapi import FastAPI, UploadFile, File, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from ingest import ingest
from transform_pyspark import transform
from aggregate_sql import aggregate
from llm_insights import generate_insight

app = FastAPI(title="LLM Data Pipeline for Business Insights")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))

RAW_PATH = "data/raw/Ecommerce_Sales_Data_2024_2025.csv"


def date_to_year_week(target_date: datetime.date) -> str:
    year = target_date.year
    week_num = target_date.isocalendar()[1]
    return f"{year}-W{week_num:02d}"


@app.get("/", response_class=HTMLResponse)
def upload_form(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/generate", response_class=HTMLResponse)
async def generate(request: Request, file: UploadFile = File(...), target_date: str = Form(...)):
    os.makedirs(os.path.dirname(RAW_PATH), exist_ok=True)
    with open(RAW_PATH, "wb") as f:
        shutil.copyfileobj(file.file, f)

    ingest()
    transform()

    parsed_date = datetime.date.fromisoformat(target_date)
    target_week = date_to_year_week(parsed_date)

    try:
        metrics = aggregate(target_week)
    except (ValueError, KeyError) as e:
        return templates.TemplateResponse("error.html", {
            "request": request,
            "message": f"No comparable data found for week {target_week} "
                       f"(derived from {target_date}). {e}",
        })

    insight = generate_insight(metrics)

    current = metrics["current_week_metrics"]
    prior = metrics["prior_week_metrics"]

    return templates.TemplateResponse("result.html", {
        "request": request,
        "current_week": metrics["current_week"],
        "prior_week": metrics["prior_week"],
        "severity": insight["severity"],
        "severity_label": insight["severity"].upper(),
        "explanation": insight["explanation"],
        "recommended_action": insight["recommended_action"],
        "headline_json": json.dumps(insight["headline"]),
        "current_revenue": f"{current['total_revenue']:,.2f}",
        "prior_revenue": f"{prior['total_revenue']:,.2f}",
        "current_orders": current["order_count"],
        "prior_orders": prior["order_count"],
        "revenue_change_pct": metrics["revenue_change_pct"],
        "raw_metrics": json.dumps(metrics, indent=2),
    })