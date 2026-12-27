import json

import pandas as pd
import pytest

from moderation.data import (
    LABEL_COLUMNS,
    build_binary_dataset,
    load_raw,
    mask_dataset,
    prepare,
    split_dataset,
)


def make_raw(n_clean=400, n_toxic=100):
    rows = []
    for i in range(n_clean):
        rows.append({"id": f"c{i}", "comment_text": f"nice comment number {i}", **{c: 0 for c in LABEL_COLUMNS}})
    for i in range(n_toxic):
        row = {"id": f"t{i}", "comment_text": f"you idiot number {i}", **{c: 0 for c in LABEL_COLUMNS}}
        row["insult"] = 1
        rows.append(row)
    # edge cases
    rows.append({"id": "e1", "comment_text": "   ", **{c: 0 for c in LABEL_COLUMNS}})
    rows.append({"id": "e2", "comment_text": None, **{c: 0 for c in LABEL_COLUMNS}})
    rows.append({"id": "e3", "comment_text": "nice comment number 0", **{c: 0 for c in LABEL_COLUMNS}})  # duplicate
    rows.append({"id": "p1", "comment_text": "mail me jo@mail.com", **{c: 0 for c in LABEL_COLUMNS}})
    return pd.DataFrame(rows)


def test_label_is_any_of_six():
    df = make_raw()
    binary = build_binary_dataset(df)
    assert binary["label"].isin([0, 1]).all()
    assert binary["label"].sum() == 100


def test_blank_missing_and_duplicate_rows_dropped():
    binary = build_binary_dataset(make_raw())
    ids = set(binary["id"])
    assert not ids & {"e1", "e2", "e3"}


def test_mask_dataset_removes_pii():
    masked = mask_dataset(build_binary_dataset(make_raw()))
    row = masked[masked["id"] == "p1"].iloc[0]
    assert row["text"] == "mail me [EMAIL]"
    assert row["pii_items"] == 1
    assert "comment_text" not in masked.columns


def test_split_sizes_stratified_and_disjoint():
    masked = mask_dataset(build_binary_dataset(make_raw()))
    train, val, test = split_dataset(masked)
    assert len(train) + len(val) + len(test) == len(masked)
    assert not (set(train["id"]) & set(val["id"]))
    assert not (set(train["id"]) & set(test["id"]))
    assert not (set(val["id"]) & set(test["id"]))
    shares = [f["label"].mean() for f in (train, val, test)]
    assert max(shares) - min(shares) < 0.02


def test_split_is_reproducible():
    masked = mask_dataset(build_binary_dataset(make_raw()))
    a = split_dataset(masked)[2]["id"].tolist()
    b = split_dataset(masked)[2]["id"].tolist()
    assert a == b


def test_prepare_writes_files_and_no_raw_text(tmp_path):
    raw_path = tmp_path / "train.csv"
    make_raw().to_csv(raw_path, index=False)
    out = tmp_path / "processed"
    manifest = prepare(raw_path, out)

    for name in ("train.csv", "val.csv", "test.csv", "manifest.json"):
        assert (out / name).exists()
    assert manifest["comments_with_pii"] == 1
    assert json.loads((out / "manifest.json").read_text())["seed"] == 42
    assert "jo@mail.com" not in (out / "train.csv").read_text()
    assert "jo@mail.com" not in (out / "val.csv").read_text()
    assert "jo@mail.com" not in (out / "test.csv").read_text()


def test_missing_file_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw(tmp_path / "nope.csv")


def test_missing_columns_rejected(tmp_path):
    p = tmp_path / "bad.csv"
    pd.DataFrame({"id": [1], "comment_text": ["x"]}).to_csv(p, index=False)
    with pytest.raises(ValueError):
        load_raw(p)