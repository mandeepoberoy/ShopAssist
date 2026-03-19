"""
pipeline.py
Top-level orchestrator: dialogue_mgmt_system().

Ties together all three phases:
  Phase 1 – Requirement gathering  (conversation.py)
  Phase 2 – Matching & scoring     (matching.py)
  Phase 3 – Purchase intent        (purchase.py)
"""

from .llm import get_chat_completions
from .moderation import is_flagged
from .conversation import (
    initialize_conversation,
    intent_confirmation_layer,
    dictionary_present,
)
from .matching import (
    compare_laptops_with_user,
    recommendation_validation,
    initialize_conv_reco,
)
from .purchase import (
    initialize_purchase_conversation,
    purchase_intent_confirmation_layer,
    laptop_present,
    scrape_google_for_links,
    finalize_conv_reco,
)

_FLAGGED_MSG = (
    "Sorry, this message has been flagged as inappropriate. "
    "Please restart your conversation."
)


def _check_moderation(text: str) -> bool:
    """Return True and print a warning if text is flagged."""
    if is_flagged(text):
        print(_FLAGGED_MSG)
        return True
    return False


def dialogue_mgmt_system() -> None:
    """
    Run the full ShopAssist conversational pipeline in the terminal.

    Flow:
      1. Greet the user.
      2. Loop – gather requirements via conversation.py until all 6 keys are confirmed.
      3. Score laptops and present top-3 recommendations.
      4. Loop – detect purchase intent via purchase.py; when confirmed, scrape vendor links.
      Type 'exit' at any prompt to quit.
    """
    # ── Initialise both conversation tracks ─────────────────────────────────
    conversation = initialize_conversation()
    purchase_conversation = initialize_purchase_conversation()

    # ── Greet the user ───────────────────────────────────────────────────────
    introduction = get_chat_completions(conversation)
    print("\n" + introduction + "\n")

    # State flags
    top_3_laptops: str | None = None     # JSON string from compare_laptops_with_user
    top3_text: str | None = None         # Formatted recommendation text shown to user
    recommendation_made: bool = False

    # ── Main loop ────────────────────────────────────────────────────────────
    while True:
        user_input = input("You: ").strip()

        if user_input.lower() == "exit":
            print("Goodbye!")
            break

        if not user_input:
            continue

        # Moderation on user input
        if _check_moderation(user_input):
            break

        # ── Phase 3: post-recommendation purchase intent ─────────────────────
        if recommendation_made:
            purchase_conversation.append({"role": "user", "content": user_input})
            purchase_reply = get_chat_completions(purchase_conversation)

            if _check_moderation(purchase_reply):
                break

            confirmation = purchase_intent_confirmation_layer(purchase_reply, top3_text)
            intent = confirmation.get("intent", "No")
            print(f"[debug] Purchase intent: {intent}")

            if intent == "Yes":
                # Extract laptop name → scrape → present links
                matched = laptop_present(purchase_reply, top3_text)
                lap_name = matched.get("output", "")
                print(f"\nFetching vendor links for: {lap_name} …\n")
                top_links = scrape_google_for_links(lap_name)

                if top_links:
                    purchase_reco = finalize_conv_reco(top_links)
                    recommendation = get_chat_completions(purchase_reco)
                    print("\n" + recommendation + "\n")
                else:
                    print(
                        "Sorry, I could not find live vendor links right now. "
                        "Please search for this laptop on Google Shopping directly."
                    )
            else:
                # Keep chatting about the recommendations
                purchase_conversation.append(
                    {"role": "assistant", "content": purchase_reply}
                )
                print("\nAssistant: " + purchase_reply + "\n")
            continue

        # ── Phase 1 & 2: requirement gathering → recommendation ──────────────
        conversation.append({"role": "user", "content": user_input})
        response_assistant = get_chat_completions(conversation)

        if _check_moderation(response_assistant):
            break

        confirmation = intent_confirmation_layer(response_assistant)
        result = confirmation.get("result", "No")
        print(f"[debug] Profile complete: {result}")

        if result == "Yes":
            # All 6 keys collected – move to matching
            print("\nAssistant: " + response_assistant + "\n")
            print("✓ Profile captured. Fetching laptop recommendations…\n")

            user_profile = dictionary_present(response_assistant)
            top_3_laptops = compare_laptops_with_user(user_profile)

            validated = recommendation_validation(top_3_laptops)

            if not validated:
                print(
                    "I could not find laptops that match all your requirements within budget. "
                    "Would you like to adjust your budget or requirements?"
                )
                # Reset so the user can refine
                conversation.append({"role": "assistant", "content": response_assistant})
                continue

            conv_reco = initialize_conv_reco(validated)
            top3_text = get_chat_completions(conv_reco)
            print("\nAssistant: " + top3_text + "\n")
            recommendation_made = True

        else:
            # Keep gathering requirements
            conversation.append({"role": "assistant", "content": response_assistant})
            print("\nAssistant: " + response_assistant + "\n")
