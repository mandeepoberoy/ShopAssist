"""
config.py
Load all configuration from environment variables (via .env).
Import `settings` anywhere in the package instead of touching os.environ directly.
"""

import os
from dotenv import load_dotenv

# Load .env from the project root (works whether you run from root or a subdir)
load_dotenv()


def _require(key: str) -> str:
    value = os.getenv(key)
    if not value:
        raise EnvironmentError(
            f"Missing required environment variable: {key}\n"
            f"Copy .env.example to .env and fill in your values."
        )
    return value


class Settings:
    openai_api_key: str = _require("OPENAI_API_KEY")
    laptop_data_path: str = os.getenv("LAPTOP_DATA_PATH", "data/laptop_data.csv")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
    min_recommendation_score: int = int(os.getenv("MIN_RECOMMENDATION_SCORE", "2"))


settings = Settings()
