"""OpenAI moderation wrapper."""

from openai import OpenAI

from .config import settings


def is_flagged(text: str) -> bool:
    """Return True if OpenAI moderation flags the text."""
    client = OpenAI(api_key=settings.openai_api_key)
    response = client.moderations.create(input=text)
    return response.results[0].flagged
