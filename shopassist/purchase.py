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
from urllib.parse import quote_plus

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

_SKIP_VENDOR_PHRASES = (
    "free delivery",
    "rated ",
    "go to product",
    "day returns",
    "also nearby",
    "off maximum",
)


def _price_sort_key(price: str) -> int:
    digits = re.sub(r"[^\d]", "", str(price))
    return int(digits) if digits else 0


def _parse_product_aria_label(label: str) -> dict | None:
    """Parse Google Shopping product-card aria-label into name / price / vendor."""
    if not label or "Current price:" not in label:
        return None

    price_match = re.search(
        r"Current price:\s*(₹[\d,]+|Rs\.?\s*[\d,]+|\$[\d,.]+)",
        label,
        flags=re.IGNORECASE,
    )
    if not price_match:
        return None
    price = price_match.group(1).strip()

    name = label[: price_match.start()].strip(" .")
    name = re.sub(r"\s+Also nearby\.?$", "", name, flags=re.IGNORECASE).strip(" .")
    if not name:
        return None

    rest = label[price_match.end() :].lstrip(" .")
    vendor = "N/A"
    for part in re.split(r"\.\s+", rest):
        cleaned = part.strip(" .")
        if not cleaned:
            continue
        lower = cleaned.lower()
        if any(phrase in lower for phrase in _SKIP_VENDOR_PHRASES):
            continue
        if lower.startswith("current price"):
            continue
        vendor = cleaned.replace(" & more", "").strip()
        break

    query = name if vendor == "N/A" else f"{name} {vendor}"
    vendor_link = (
        "https://www.google.com/search?tbm=shop&hl=en&gl=in&q=" + quote_plus(query)
    )
    return {
        "Name": name,
        "Price": price,
        "Vendor Name": vendor,
        "Vendor Website Link": vendor_link,
    }


def _build_chrome(headless: bool = True):
    from selenium import webdriver
    from selenium.webdriver.chrome.service import Service
    from webdriver_manager.chrome import ChromeDriverManager

    options = webdriver.ChromeOptions()
    if headless:
        options.add_argument("--headless=new")
    options.add_argument("--disable-gpu")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--window-size=1920,1080")
    options.add_argument("--lang=en-IN")
    options.add_argument(
        "user-agent=Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/150.0.7871.125 Safari/537.36"
    )
    options.add_experimental_option("excludeSwitches", ["enable-automation"])
    options.add_experimental_option("useAutomationExtension", False)
    options.add_argument("--disable-blink-features=AutomationControlled")

    driver = webdriver.Chrome(
        service=Service(ChromeDriverManager().install()), options=options
    )
    driver.execute_cdp_cmd(
        "Page.addScriptToEvaluateOnNewDocument",
        {
            "source": "Object.defineProperty(navigator, 'webdriver', {get: () => undefined});"
        },
    )
    return driver


def _extract_legacy_cards(driver) -> list[dict]:
    from selenium.webdriver.common.by import By

    laptop_data = []
    results = driver.find_elements(By.CSS_SELECTOR, "div.sh-dgr__content")
    for result in results:
        try:
            name = result.find_element(
                By.CSS_SELECTOR, "h3.tAxDx, h3, h4"
            ).get_attribute("textContent").strip()
        except Exception:
            name = "N/A"

        try:
            price = result.find_element(
                By.CSS_SELECTOR, "span.a8Pemb.OFFNJ, span.a8Pemb"
            ).text
        except Exception:
            price = "N/A"

        try:
            vendor_name = result.find_element(
                By.CSS_SELECTOR, "div.aULzUe.IuHnof, div.aULzUe"
            ).text
        except Exception:
            vendor_name = "N/A"

        try:
            vendor_link = result.find_element(
                By.CSS_SELECTOR, "a.shntl, a[href]"
            ).get_attribute("href")
            if vendor_link and vendor_link.startswith("https://www.google.com/url?url="):
                vendor_link = vendor_link.replace(
                    "https://www.google.com/url?url=", ""
                )
        except Exception:
            vendor_link = "N/A"

        if name != "N/A" or price != "N/A":
            laptop_data.append(
                {
                    "Name": name,
                    "Price": price,
                    "Vendor Name": vendor_name,
                    "Vendor Website Link": vendor_link,
                }
            )
    return laptop_data


def scrape_google_shopping_laptops(search_query: str) -> pd.DataFrame:
    """
    Scrape Google Shopping for the given search query using Selenium (headless Chrome).

    Args:
        search_query: Laptop name + key specs (e.g. "Acer Predator Helios i7 15.6 price").

    Returns:
        DataFrame with columns: Name, Price, Vendor Name, Vendor Website Link.
        Returns an empty DataFrame on error.
    """
    from selenium.webdriver.common.by import By

    driver = _build_chrome(headless=True)

    try:
        url = (
            "https://www.google.com/search?tbm=shop&hl=en&gl=in&q="
            + quote_plus(search_query)
        )
        driver.get(url)
        time.sleep(5)

        current = driver.current_url or ""
        page = driver.page_source or ""
        if "/sorry/" in current or "unusual traffic" in page.lower():
            print(
                "[scraper] Google blocked the request with a CAPTCHA. "
                "Try again in a few minutes."
            )
            return pd.DataFrame()

        laptop_data: list[dict] = []
        seen: set[tuple[str, str]] = set()
        cards = driver.find_elements(
            By.CSS_SELECTOR,
            'div.njFjte[aria-label*="Current price"], '
            '[aria-label*="Go to product viewer for this item"]',
        )
        for card in cards:
            parsed = _parse_product_aria_label(card.get_attribute("aria-label") or "")
            if not parsed:
                continue
            key = (parsed["Name"], parsed["Price"])
            if key in seen:
                continue
            seen.add(key)
            laptop_data.append(parsed)

        if not laptop_data:
            laptop_data = _extract_legacy_cards(driver)

        df = pd.DataFrame(laptop_data)
        if not df.empty:
            df = df.sort_values(
                "Price",
                key=lambda col: col.map(_price_sort_key),
                ascending=True,
            )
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
