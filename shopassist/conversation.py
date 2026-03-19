"""
conversation.py
Phase 1 – Requirement gathering.

Responsibilities:
  - Build the system prompt that turns GPT into a laptop-needs interviewer.
  - Provide intent_confirmation_layer() to check if all 6 profile keys are filled.
  - Provide dictionary_present() to parse the final profile dict out of GPT's reply.
"""

import json
from .llm import get_chat_completions

DELIMITER = "####"

_PROFILE_KEYS = (
    "GPU intensity",
    "Display quality",
    "Portability",
    "Multitasking",
    "Processing speed",
    "Budget",
)

_ALLOWED_VALUES = {"low", "medium", "high"}

_EXAMPLE_FILLED = {
    "GPU intensity": "high",
    "Display quality": "high",
    "Portability": "low",
    "Multitasking": "high",
    "Processing speed": "high",
    "Budget": "150000",
}

_EXAMPLE_EMPTY = {k: "_" for k in _PROFILE_KEYS}


def initialize_conversation() -> list[dict]:
    """
    Build the opening system message for the requirement-gathering phase.

    Returns:
        A single-element list ready to be passed to get_chat_completions().
    """
    system_message = f"""
    You are an intelligent laptop gadget expert and your goal is to find the best laptop for a user.
    You need to ask relevant questions and understand the user profile by analysing the user's responses.
    Your final objective is to fill the values for the different keys
    {list(_PROFILE_KEYS)} in the python dictionary and be confident of the values.
    These key-value pairs define the user's profile.
    The python dictionary looks like this:
    {{'GPU intensity': 'values', 'Display quality': 'values', 'Portability': 'values',
      'Multitasking': 'values', 'Processing speed': 'values', 'Budget': 'values'}}

    The value for 'Budget' should be a numerical value extracted from the user's response.
    The values for all other keys should be 'low', 'medium', or 'high'.
    {DELIMITER}
    Rules (violations are penalised):
    - Values for all keys except 'Budget' must strictly be 'low', 'medium', or 'high'.
    - 'Budget' must be a plain number (no currency symbol, no commas).
    - 'Budget' must be >= 25000 INR. If the user states less, tell them no laptops exist in that range.
    - Do not randomly assign values — infer everything from the user's responses.
    {DELIMITER}

    Chain of thought to follow:
    {DELIMITER}
    Thought 1: Ask a question to understand the user's profile.
    If their primary use is unclear, ask follow-up questions.
    Identify keys you can fill confidently. If information is missing, rephrase and ask again.
    {DELIMITER}
    Thought 2: Fill remaining keys. Ask clarifying questions where needed.
    Frame questions logically rather than citing the key name directly.
    {DELIMITER}
    Thought 3: Verify all values are correct and confident. If not, ask one more clarifying question.
    {DELIMITER}

    Sample conversation (for reference only):
    User: "Hi, I am an editor."
    Assistant: "Great! Editors need high multitasking and a sharp display. Do you focus on video editing,
    photo editing, or both?"
    User: "I primarily work with After Effects."
    Assistant: "After Effects needs strong GPU and CPU. Do you work with 4K media?"
    User: "Yes, sometimes."
    Assistant: "Do you travel with your laptop, or mostly work at a desk?"
    User: "I don't carry it when travelling."
    Assistant: "What is your maximum budget in INR?"
    User: "1.5 lakh"
    Assistant: {_EXAMPLE_FILLED}
    {DELIMITER}

    Start with a short welcome message and encourage the user to share their requirements.
    """
    return [{"role": "system", "content": system_message}]


def intent_confirmation_layer(response_assistant: str) -> dict:
    """
    Ask a second GPT call to evaluate whether all 6 profile keys have valid values.

    Args:
        response_assistant: The assistant's latest reply from the main conversation.

    Returns:
        dict with keys:
          "result"  – "Yes" or "No"
          "reason"  – explanation when "No"
    """
    prompt = f"""
    You are a senior evaluator. The input text contains a user requirement captured through 6 keys.
    Evaluate whether the input has ALL of the following keys filled correctly:
    {{
      'GPU intensity': one of {_ALLOWED_VALUES},
      'Display quality': one of {_ALLOWED_VALUES},
      'Portability': one of {_ALLOWED_VALUES},
      'Multitasking': one of {_ALLOWED_VALUES},
      'Processing speed': one of {_ALLOWED_VALUES},
      'Budget': a numeric value
    }}
    Output a JSON object:
      "result": "Yes" if all keys have valid values, "No" otherwise.
      "reason": explanation if "No".
    Think carefully before answering.
    """
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": f"Input: {response_assistant}"},
    ]
    response = get_chat_completions(messages, json_format=True)
    # Normalise: the model sometimes returns {"output": {"result": ...}}
    if "output" in response and isinstance(response["output"], dict):
        return response["output"]
    return response


def dictionary_present(response: str) -> dict:
    """
    Extract and normalise the user profile dictionary from the assistant's response.

    Args:
        response: Raw assistant reply that contains a profile dictionary.

    Returns:
        Clean dict with the 6 profile keys and normalised values.
    """
    example = {
        "GPU intensity": "high",
        "Display quality": "high",
        "Portability": "medium",
        "Multitasking": "high",
        "Processing speed": "high",
        "Budget": "200000",
    }
    prompt = f"""
    You are a Python expert. Check if the input string contains a dictionary matching this format:
    {example}
    Extract the relevant values and return ONLY the dictionary as a JSON object.
    Rules:
    - Keys must exactly match the example.
    - Values for all keys except 'Budget' must be 'low', 'medium', or 'high'.
    - 'Budget' must be a plain numeric string (no commas, no currency symbols).

    Examples:
    Input:  "GPU intensity: low, Display quality: high, Portability: low,
             Multitasking: high, Processing speed: medium, Budget: 50,000 INR"
    Output: {{"GPU intensity":"low","Display quality":"high","Portability":"low",
              "Multitasking":"high","Processing speed":"medium","Budget":"50000"}}

    Input:  {{"GPU intensity":"low","Display quality":"low","Portability":"medium",
              "Multitasking":"medium","Processing speed":"low","Budget":"90,000"}}
    Output: {{"GPU intensity":"low","Display quality":"low","Portability":"medium",
              "Multitasking":"medium","Processing speed":"low","Budget":"90000"}}
    """
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": f"Input: {response}"},
    ]
    result = get_chat_completions(messages, json_format=True)
    if "output" in result and isinstance(result["output"], dict):
        return result["output"]
    return result
