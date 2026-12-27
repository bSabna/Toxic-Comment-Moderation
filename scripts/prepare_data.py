"""Run Phase 2 from the project root:  python scripts/prepare_data.py"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from moderation.data import prepare  # noqa: E402

if __name__ == "__main__":
    raw = sys.argv[1] if len(sys.argv) > 1 else ROOT / "data" / "raw" / "train.csv"
    out = sys.argv[2] if len(sys.argv) > 2 else ROOT / "data" / "processed"
    manifest = prepare(raw, out)
    print(json.dumps(manifest, indent=2))
    print(f"\nSaved train.csv, val.csv, test.csv and manifest.json to {out}")