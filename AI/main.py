import sys
import textwrap

import gemini_rest
import gemini_sdk
import huggingface_demo


PROVIDERS = {
    "rest": gemini_rest,
    "sdk": gemini_sdk,
    "hf": huggingface_demo,
}
DEFAULT_PROVIDER = "sdk"

LINE = "=" * 40
WRAP_WIDTH = 40

SYSTEM_PROMPT = (
    "You are a helpful AI chatbot in a terminal. "
    "Answer in plain text only: no markdown, no asterisks, no headings. "
    "Keep answers short and clear. "
    "For lists, use the format '1. item' with one item per line."
)


def print_banner() -> None:
    print(LINE)
    print("       PYTHON AI CHATBOT")
    print(LINE)


def format_reply(text: str) -> str:
    """Wrap long lines so the output stays narrow like the sample."""
    lines = []
    for line in text.strip().splitlines():
        lines.append(textwrap.fill(line, WRAP_WIDTH) if line.strip() else "")
    return "\n".join(lines)


def main() -> None:
    provider_key = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PROVIDER
    provider = PROVIDERS.get(provider_key)
    if provider is None:
        print(f"Unknown provider '{provider_key}'. Use: rest, sdk or hf")
        return

    print_banner()
    name = input("\nEnter your name: ").strip() or "You"

    print(f"\nWelcome {name}!")
    print("Ask me anything. Type 'exit' to quit.")

    history = []  # remembers the conversation for follow-up questions

    while True:
        try:
            user_input = input(f"\n{name}: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            break

        history.append({"role": "user", "content": user_input})

        try:
            reply = provider.generate(history, SYSTEM_PROMPT)
        except Exception as error:
            history.pop()  # drop the failed question so history stays clean
            print(f"\nAI:\nSorry, something went wrong: {error}")
            continue

        history.append({"role": "assistant", "content": reply})
        print("\nAI:")
        print(format_reply(reply))

    print("\nThank you for using the chatbot!")


if __name__ == "__main__":
    main()
