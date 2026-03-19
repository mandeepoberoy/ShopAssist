# ShopAssist — Laptop Recommendation Chatbot

A conversational laptop recommendation pipeline powered by OpenAI GPT-3.5-turbo.

# Changed required
Chaning selenium scrapper with better alternatives (code fails at scrapping)

## Project structure

```
shopassist/
├── shopassist/
│   ├── __init__.py
│   ├── config.py          # Env/config loading
│   ├── llm.py             # OpenAI client + chat completions
│   ├── moderation.py      # Moderation check
│   ├── conversation.py    # Phase 1 – requirement gathering prompts & loop
│   ├── matching.py        # Phase 2 – product mapping & scoring
│   ├── purchase.py        # Phase 3 – purchase intent & vendor link scraping
│   └── pipeline.py        # dialogue_mgmt_system – orchestrates all phases
├── tests/
│   ├── __init__.py
│   ├── test_matching.py
│   └── test_conversation.py
├── data/
│   └── laptop_data.csv    # Place your dataset here
├── .env.example
├── requirements.txt
├── setup.py
└── main.py                # Entry point
```

## Setup

### 1. Clone & install

```bash
git clone <your-repo-url>
cd shopassist
pip install -e .
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### 3. Add your data

Place `laptop_data.csv` in the `data/` directory. The CSV must have columns:
`Brand`, `Model Name`, `Description`, `Price`, `Core`, `Display Size`

### 4. Run

```bash
python main.py
```

## Environment variables

| Variable | Description |
|---|---|
| `OPENAI_API_KEY` | Your OpenAI API key |
| `LAPTOP_DATA_PATH` | Path to CSV (default: `data/laptop_data.csv`) |
| `OPENAI_MODEL` | Model to use (default: `gpt-3.5-turbo`) |
| `MIN_RECOMMENDATION_SCORE` | Min score to show a laptop (default: `2`) |

## Pipeline phases

**Phase 1 – Requirement gathering**: GPT asks the user questions to fill 6 profile keys: GPU intensity, display quality, portability, multitasking, processing speed, and budget. An intent confirmation layer validates all keys before proceeding.

**Phase 2 – Matching & scoring**: Each laptop in the dataset under the user's budget is mapped to the same 6 dimensions via GPT, scored against user requirements, and the top 3 are returned.

**Phase 3 – Purchase intent**: Once the user expresses interest in a specific laptop, Selenium scrapes Google Shopping for live vendor links and prices.

## Running tests

```bash
pytest tests/
```
# ShopAssist
