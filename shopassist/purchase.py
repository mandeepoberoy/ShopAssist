"""
purchase.py
Phase 3 – Purchase intent detection & vendor link scraping.

Responsibilities:
  - initialize_purchase_conversation(): system prompt for the purchase-intent sub-chat.
  - purchase_intent_confirmation_layer(): detect if the user wants to buy a specific laptop.
  - laptop_present(): extract the exact laptop name the user mentioned.
  - scrape_google_shopping_laptops(): Selenium scrape of Google Shopping results.
  - scrape_google_for_links(): thin wrapper that calls the scraper and returns top results.
  - finalize_conv_reco(): build the message that presents vendor links to the user.
"""

import re
import time
import pandas as pd
from .llm import get_chat_completions


# ── Phase 3 conversation init ────────────────────────────────────────────────

def initialize_purchase_conversation() -> list[dict]:
    """
    System prompt for the purchase-intent sub-conversation.
    This runs in parallel with the main conversation after recommendations are made.
    """
    system_message = """
    You are an intelligent laptop sales assistant. Your goal is to understand which specific
    laptop the user wants to purchase from the ones that have been recommended.
    Ask clarifying questions if the user's intent is unclear.
    """
    return [{"role": "system", "content": system_message}]


# ── Intent & laptop extraction ───────────────────────────────────────────────

def purchase_intent_confirmation_layer(
    response_assistant: str, top3_recommendation: str
) -> dict:
    """
    Detect whether the user's message expresses intent to buy a laptop from the top-3 list.

    Args:
        response_assistant:    Latest assistant reply in the purchase sub-conversation.
        top3_recommendation:   The formatted recommendation text shown to the user
                               (used to extract the laptop names for matching).

    Returns:
        dict with:
          "intent" – "Yes" or "No"
          "reason" – explanation when "No"
    """
    laptop_list = re.findall(r"\d+\.\s(.*?):", top3_recommendation)

    prompt = f"""
    You are an assistant that checks whether the user is expressing intent to purchase
    a laptop from this list: {laptop_list}.

    If the user mentions any laptop name (even partially), set intent to "Yes".
    You will be heavily penalised if you mark intent as "No" when the user clearly
    references a laptop name.

    Examples:
    User: "I want to buy Acer Predator" → {{"intent": "Yes"}}
    User: "Where can I find more info on Asus ROG?" → {{"intent": "Yes"}}
    User: "Which one has the best battery life?" → {{"intent": "No", "reason": "..."}}

    Return a JSON object with keys "intent" ("Yes"/"No") and "reason" (if "No").
    """
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": f"User message: {response_assistant}"},
    ]
    result = get_chat_completions(messages, json_format=True)
    if "output" in result and isinstance(result["output"], dict):
        return result["output"]
    return result


def laptop_present(response: str, top3_recommendation: str) -> dict:
    """
    Extract the exact laptop name the user mentioned from the recommendation list.

    Args:
        response:            The user's (or purchase assistant's) latest message.
        top3_recommendation: Formatted recommendation text to extract candidates from.

    Returns:
        dict with key "output" containing the matched laptop name string.
    """
    laptop_list = re.findall(r"\d+\.\s(.*?):", top3_recommendation)

    prompt = f"""
    You are a sales expert. Check if the input contains a laptop name similar to
    any item in {laptop_list}.

    Return the matched laptop name in a JSON object with key "output".

    Examples:
    Input: "I want to purchase the latest Acer Predator"
    Output: {{"output": "Acer Predator laptop"}}

    Input: "Where can I get more information on Asus ROG Strix?"
    Output: {{"output": "Asus ROG Strix laptop"}}
    """
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": f"User input: {response}"},
    ]
    return get_chat_completions(messages, json_format=True)


# ── Selenium scraping ────────────────────────────────────────────────────────

def scrape_google_shopping_laptops(search_query: str) -> pd.DataFrame:
    """
    Scrape Google Shopping for the given search query using Selenium (headless Chrome).

    Args:
        search_query: Laptop name + key specs (e.g. "Acer Predator Helios i7 15.6 price").

    Returns:
        DataFrame with columns: Name, Price, Vendor Name, Vendor Website Link.
        Returns an empty DataFrame on error.
    """
    from selenium import webdriver
    from selenium.webdriver.common.by import By
    from selenium.webdriver.common.keys import Keys
    from selenium.webdriver.support.ui import WebDriverWait
    from selenium.webdriver.support import expected_conditions as EC
    from selenium.webdriver.chrome.service import Service
    from webdriver_manager.chrome import ChromeDriverManager

    options = webdriver.ChromeOptions()
    options.add_argument("--headless")
    options.add_argument("--disable-gpu")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")

    driver = webdriver.Chrome(
        service=Service(ChromeDriverManager().install()), options=options
    )

    try:
        driver.get("https://www.google.com/shopping")
        wait = WebDriverWait(driver, 300)
        search_box = wait.until(EC.presence_of_element_located((By.NAME, "q")))
        search_box.send_keys(search_query)
        search_box.send_keys(Keys.RETURN)
        time.sleep(5)

        laptop_data = []
        results = driver.find_elements(By.CSS_SELECTOR, "div.sh-dgr__content")

        for result in results:
            try:
                name = result.find_element(
                    By.CSS_SELECTOR, "h3.tAxDx"
                ).get_attribute("textContent").strip()
            except Exception:
                name = "N/A"

            try:
                price = result.find_element(By.CSS_SELECTOR, "span.a8Pemb.OFFNJ").text
            except Exception:
                price = "N/A"

            try:
                vendor_name = result.find_element(
                    By.CSS_SELECTOR, "div.aULzUe.IuHnof"
                ).text
            except Exception:
                vendor_name = "N/A"

            try:
                vendor_link = result.find_element(
                    By.CSS_SELECTOR, "a.shntl"
                ).get_attribute("href")
                if vendor_link and vendor_link.startswith("https://www.google.com/url?url="):
                    vendor_link = vendor_link.replace(
                        "https://www.google.com/url?url=", ""
                    )
            except Exception:
                vendor_link = "N/A"

            laptop_data.append(
                {
                    "Name": name,
                    "Price": price,
                    "Vendor Name": vendor_name,
                    "Vendor Website Link": vendor_link,
                }
            )

        df = pd.DataFrame(laptop_data)
        if not df.empty:
            df = df.sort_values("Price", ascending=False)
        return df

    except Exception as exc:
        print(f"[scraper] Error: {exc}")
        return pd.DataFrame()

    finally:
        driver.quit()


def scrape_google_for_links(laptop_name: str) -> list[dict]:
    """
    Convenience wrapper: scrape and return up to 10 results as a list of dicts.

    Args:
        laptop_name: Name extracted by laptop_present().

    Returns:
        List of dicts with keys: Name, Price, Vendor Name, Vendor Website Link.
    """
    df = scrape_google_shopping_laptops(laptop_name)
    if df.empty:
        return []
    return df.head(10).to_dict("records")


# ── Final recommendation presentation ───────────────────────────────────────

def finalize_conv_reco(recommended_links: list[dict]) -> list[dict]:
    """
    Build the message that presents scraped vendor links to the user.

    Args:
        recommended_links: Output of scrape_google_for_links().

    Returns:
        Messages list ready for get_chat_completions().
    """
    system_message = """
    You are an intelligent laptop sales assistant. Present the following purchase options
    to the user in ascending order of price:

    1. <Laptop Name>
       Price: <Price>
       Vendor: <Vendor Name>
       Link: <Purchase Link>

    Be concise and helpful.
    """
    user_message = f"Purchase options: {recommended_links}"
    return [
        {"role": "system", "content": system_message},
        {"role": "assistant", "content": user_message},
    ]
