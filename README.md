# ShopAssist — Agentic laptop recommendation chatbot

Conversational laptop shopping assistant for India. A LangGraph tool-calling agent gathers needs, scores a local catalog with deterministic rules, and looks up buy links with DuckDuckGo.

This replaces the original GPT-3.5 prompt loop and Selenium Google Shopping scraper.

## Project structure

```
shopassist/
├── agent.py        # LangGraph create_agent factory
├── tools.py        # update profile, recommend, vendor search
├── catalog.py      # CSV load + heuristic scoring
├── vendors.py      # DuckDuckGo lookup
├── models.py       # Pydantic schemas
├── config.py       # Environment settings
├── moderation.py   # OpenAI moderation
└── pipeline.py     # Terminal chat loop
data/laptop_data.csv
main.py
```

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -e ".[dev]"
cp env.example .env
# Edit .env and add OPENAI_API_KEY
python main.py
```

Type `exit` to quit.

## Environment variables

| Variable | Description |
|---|---|
| `OPENAI_API_KEY` | OpenAI API key |
| `OPENAI_MODEL` | Chat model (default: `gpt-4o-mini`) |
| `LAPTOP_DATA_PATH` | Catalog CSV (default: `data/laptop_data.csv`) |
| `MIN_RECOMMENDATION_SCORE` | Minimum match score to show a laptop (default: `2`) |
| `VENDOR_RESULT_COUNT` | DuckDuckGo results per lookup (default: `5`) |

The CSV must have columns: `Brand`, `Model Name`, `Description`, `Price`, `Core`, `Display Size`.

## How the agent works

The model does not hard-code a 3-phase state machine. It calls tools:

1. **update_user_profile** — stores GPU, display, portability, multitasking, processing speed (`low`/`medium`/`high`) and budget in INR.
2. **recommend_laptops** — filters the catalog by budget and scores each row with the same spec rules the old GPT classifier used (GPU, RAM, weight, resolution, CPU). No extra LLM call per laptop.
3. **find_vendor_offers** — DuckDuckGo web results for a chosen laptop. No Selenium.

OpenAI moderation still runs on each user message and assistant reply.

## Tests

```bash
pytest test/
```
