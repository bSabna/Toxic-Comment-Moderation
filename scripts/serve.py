"""Start the moderation web service.

Run from the project root:
    python scripts/serve.py                 uses the LLM (needs LLM_API_KEY in .env)
    python scripts/serve.py --no-llm        unsure comments go straight to the human queue
    python scripts/serve.py --port 9000

Then open http://127.0.0.1:8000/docs in your browser to try it.
Stop with Ctrl+C. By default it listens on this computer only (127.0.0.1).
Set MODERATION_API_KEY in .env to require an X-API-Key header.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import uvicorn  # noqa: E402


def main():
    args = sys.argv[1:]
    if "--no-llm" in args:
        os.environ["MODERATION_NO_LLM"] = "1"
    port = int(args[args.index("--port") + 1]) if "--port" in args else 8000
    uvicorn.run("moderation.api:create_app_from_env", factory=True, host="127.0.0.1", port=port)


if __name__ == "__main__":
    main()