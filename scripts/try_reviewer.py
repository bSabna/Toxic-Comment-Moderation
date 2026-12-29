"""Try the LLM reviewer on one comment with your real API key.

Run from the project root:
    python scripts/try_reviewer.py "you are a total idiot, email me at jo@mail.com"

Needs LLM_API_KEY in your .env file. The comment is masked first, exactly as the
real pipeline will do it.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

from moderation.config import load_config  # noqa: E402
from moderation.llm_factory import build_client  # noqa: E402
from moderation.llm_reviewer import LLMReviewer, PermanentLLMError  # noqa: E402
from moderation.masking import mask_pii  # noqa: E402


def main():
    if len(sys.argv) < 2:
        print('Usage: python scripts/try_reviewer.py "comment text"')
        sys.exit(1)
    load_dotenv(ROOT / ".env")
    cfg = load_config()
    try:
        client = build_client(cfg)
    except PermanentLLMError as exc:
        print(f"Cannot start: {exc}")
        sys.exit(1)

    masked = mask_pii(sys.argv[1])
    print(f"Masked comment : {masked.text}")
    outcome = LLMReviewer(client, cfg).review(masked.text)
    if outcome.ok:
        v = outcome.verdict
        print(f"Verdict        : {v.label} (confidence {v.confidence:.2f})")
        print(f"Reason         : {v.reason}")
    else:
        print(f"Fallback       : {outcome.reason} -> this comment would go to a human")
    print(f"Attempts       : {outcome.attempts}")
    print(f"Tokens         : {outcome.input_tokens} in, {outcome.output_tokens} out")


if __name__ == "__main__":
    main()