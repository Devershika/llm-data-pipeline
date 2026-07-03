import os
import json
import sys
from groq import Groq
from dotenv import load_dotenv

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from vector_store import retrieve_similar_insights
from web_context import search_web_context

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

METRICS_PATH = "data/processed/weekly_metrics.json"
OUT_PATH = "data/processed/insight.json"

SYSTEM_PROMPT = """You are a senior business analyst reviewing weekly
e-commerce performance data. You will be given three types of context:

1. CURRENT METRICS - structured, ground-truth numbers for this week vs last.
2. PAST INTERNAL INSIGHTS - summaries of similar past weeks from this same
   business, retrieved because they resemble the current situation.
3. EXTERNAL MARKET CONTEXT - general web search results about broader retail/
   seasonal trends around this time period. This data is NOT specifically
   about this business -- treat it only as general market backdrop that MAY
   be relevant, never as a confirmed cause. Before referencing external context, check whether its timeframe actually
    overlaps with the current week. If the web results describe a different
    season or period than the current week falls in, do not connect them —
    say external context wasn't clearly relevant instead.

Your job is to explain what happened and why it matters to someone who has
5 seconds to read your response. Reference specific numbers from CURRENT
METRICS -- never use vague language like "significant change" without
citing the figure that supports it.

Rules for using each context type:
- Use PAST INTERNAL INSIGHTS to say whether this looks like a recurring
  pattern for this business specifically.
- Use EXTERNAL MARKET CONTEXT only as possible general backdrop -- phrase
  any reference to it with clear hedging language ("this coincides with
  broader reports of...", not "this was caused by...").
- If neither past insights nor web context offer a real explanation, say so
  explicitly rather than inventing one. Do not present "orders decreased"
  as an explanation for "revenue decreased" -- that is circular, not causal.

Respond with ONLY valid JSON in exactly this shape. No markdown fences, no
text before or after the JSON:
{
  "headline": "one sentence, under 20 words, stating the single most important finding",
  "explanation": "2-3 sentences explaining what happened, referencing specific numbers, noting any internal pattern match and/or hedged external context",
  "severity": "low | medium | high",
  "recommended_action": "one concrete, specific next step someone could take this week"
}
"""


def build_user_prompt(metrics: dict, internal_context: list, web_context: list) -> str:
    parts = [f"CURRENT METRICS:\n{json.dumps(metrics, indent=2)}"]

    if internal_context:
        parts.append(
            "PAST INTERNAL INSIGHTS (similar past weeks from this business):\n"
            + "\n---\n".join(internal_context)
        )
    else:
        parts.append("PAST INTERNAL INSIGHTS: none found yet.")

    if web_context:
        parts.append(
            "EXTERNAL MARKET CONTEXT (general web results, not specific to this business):\n"
            + "\n---\n".join(web_context)
        )
    else:
        parts.append("EXTERNAL MARKET CONTEXT: none available.")

    return "\n\n".join(parts)


def generate_insight(metrics: dict, internal_context: list = None, web_ctx: list = None) -> dict:
    if internal_context is None:
        internal_context = retrieve_similar_insights(metrics)
    if web_ctx is None:
        web_ctx = search_web_context(metrics)

    user_prompt = build_user_prompt(metrics, internal_context, web_ctx)

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3,
    )

    raw_content = response.choices[0].message.content

    cleaned = raw_content.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned.replace("json\n", "", 1).replace("json", "", 1)

    try:
        insight = json.loads(cleaned)
    except json.JSONDecodeError:
        print("Model did not return valid JSON. Raw output:")
        print(raw_content)
        raise

    with open(OUT_PATH, "w") as f:
        json.dump(insight, f, indent=2)

    print(f"Used {len(internal_context)} internal + {len(web_ctx)} web context item(s).\n")
    print(json.dumps(insight, indent=2))
    print(f"\nSaved insight to {OUT_PATH}")

    return insight


if __name__ == "__main__":
    with open(METRICS_PATH) as f:
        metrics = json.load(f)

    generate_insight(metrics)