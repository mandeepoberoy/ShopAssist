"""Terminal loop around the LangGraph ShopAssist agent."""

from langchain.messages import AIMessage, HumanMessage

from .agent import get_agent
from .moderation import is_flagged
from .tools import session

_FLAGGED_MSG = (
    "Sorry, this message has been flagged as inappropriate. "
    "Please restart your conversation."
)


def _last_assistant_text(messages) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage) and message.content:
            if isinstance(message.content, str):
                return message.content
            if isinstance(message.content, list):
                parts = [
                    block.get("text", "")
                    for block in message.content
                    if isinstance(block, dict)
                ]
                text = "\n".join(part for part in parts if part)
                if text:
                    return text
    return "I am not sure how to respond. Could you rephrase that?"


def dialogue_mgmt_system() -> None:
    """Run the ShopAssist agent in the terminal. Type exit to quit."""
    session.reset()
    agent = get_agent()
    history: list = []

    print("\nShopAssist is ready. Tell me how you use a laptop, or type exit to quit.\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == "exit":
            print("Goodbye!")
            break
        if not user_input:
            continue
        if is_flagged(user_input):
            print(_FLAGGED_MSG)
            break

        history.append(HumanMessage(content=user_input))
        result = agent.invoke({"messages": history})
        history = list(result["messages"])
        reply = _last_assistant_text(history)
        if is_flagged(reply):
            print(_FLAGGED_MSG)
            break
        print("\nAssistant: " + reply + "\n")
