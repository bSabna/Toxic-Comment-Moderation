"""Phase 2: load the Jigsaw data, build a yes/no label, mask PII, split, save.

Privacy: the processed files contain only MASKED text. Raw comments stay in
data/raw/ (ignored by Git) and are never copied anywhere else.

Reproducibility: a fixed random seed and stratified splits mean everyone who
runs this gets the same train/validation/test sets. A manifest records the
counts and a fingerprint of the test set so any later change is detectable.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from moderation.masking import mask_pii

LABEL_COLUMNS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
REQUIRED_COLUMNS = ["id", "comment_text", *LABEL_COLUMNS]

SEED = 42
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read the Kaggle file and check it has what we expect."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}. Put train.csv in data/raw/.")
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {path.name}: {missing}")
    return df


def build_binary_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Clean rows and create one label: 1 if ANY of the six labels is 1."""
    out = df[["id", "comment_text", *LABEL_COLUMNS]].copy()
    out["comment_text"] = out["comment_text"].astype("string")
    out = out.dropna(subset=["comment_text"])
    out["comment_text"] = out["comment_text"].str.strip()
    out = out[out["comment_text"].str.len() > 0]
    out = out.drop_duplicates(subset=["comment_text"])
    out["label"] = (out[LABEL_COLUMNS].sum(axis=1) > 0).astype(int)
    return out[["id", "comment_text", "label"]].reset_index(drop=True)


def mask_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Replace comment_text with its masked version; record how much PII was found."""
    results = [mask_pii(t) for t in df["comment_text"]]
    out = df.copy()
    out["text"] = [r.text for r in results]
    out["pii_items"] = [r.total for r in results]
    return out[["id", "text", "label", "pii_items"]]


def split_dataset(df: pd.DataFrame, seed: int = SEED):
    """Stratified train / validation / test split (keeps the toxic ratio equal)."""
    train_val, test = train_test_split(
        df, test_size=TEST_FRACTION, stratify=df["label"], random_state=seed
    )
    val_share_of_remaining = VAL_FRACTION / (1 - TEST_FRACTION)
    train, val = train_test_split(
        train_val, test_size=val_share_of_remaining, stratify=train_val["label"], random_state=seed
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def _fingerprint(df: pd.DataFrame) -> str:
    joined = "\n".join(sorted(df["id"].astype(str)))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def prepare(raw_path: str | Path, out_dir: str | Path, seed: int = SEED) -> dict:
    """Run the whole Phase 2 pipeline and return the manifest."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = load_raw(raw_path)
    binary = build_binary_dataset(raw)
    masked = mask_dataset(binary)
    train, val, test = split_dataset(masked, seed)

    splits = {"train": train, "val": val, "test": test}
    for name, frame in splits.items():
        frame.to_csv(out_dir / f"{name}.csv", index=False)

    manifest = {
        "source_rows": int(len(raw)),
        "rows_after_cleaning": int(len(binary)),
        "rows_dropped": int(len(raw) - len(binary)),
        "seed": seed,
        "comments_with_pii": int((masked["pii_items"] > 0).sum()),
        "splits": {
            name: {
                "rows": int(len(f)),
                "toxic": int(f["label"].sum()),
                "toxic_share": round(float(f["label"].mean()), 4),
            }
            for name, f in splits.items()
        },
        "test_set_fingerprint": _fingerprint(test),
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest