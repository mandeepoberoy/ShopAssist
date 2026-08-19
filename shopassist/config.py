"""Load configuration from environment variables (via .env)."""

from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
import os

_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_ROOT / ".env")


class Settings:
    """Read env on access so importing the package does not require a key."""

    @property
    def openai_api_key(self) -> str:
        value = os.getenv("OPENAI_API_KEY")
        if not value:
            raise EnvironmentError(
                "Missing required environment variable: OPENAI_API_KEY\n"
                "Copy env.example to .env and fill in your values."
            )
        return value

    @property
    def laptop_data_path(self) -> str:
        return os.getenv("LAPTOP_DATA_PATH", str(_ROOT / "data" / "laptop_data.csv"))

    @property
    def openai_model(self) -> str:
        return os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    @property
    def min_recommendation_score(self) -> int:
        return int(os.getenv("MIN_RECOMMENDATION_SCORE", "2"))

    @property
    def vendor_result_count(self) -> int:
        return int(os.getenv("VENDOR_RESULT_COUNT", "5"))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings = Settings()
