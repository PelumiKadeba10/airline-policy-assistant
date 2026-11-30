"""Manual smoke test for the LLM credentials. Makes ONE live API call (uses quota).

Run from the project root:  python -m scripts.check_llm
Not a pytest test on purpose: tests must never hit the network.
"""
from app import rag


def main() -> None:
    print(rag._build_llm().invoke("Say hello in one sentence.").content)


if __name__ == "__main__":
    main()
