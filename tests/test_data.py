import pandas as pd
import pytest

from sentiment_mlops.data import data_fingerprint, load_labeled_data, split_data
from tests.conftest import make_cfg


def _write(path, df):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def test_labels_and_neutral_handling(cfg):
    df = load_labeled_data(cfg)
    assert set(df["label"]) == {0, 1}
    with_neutral = load_labeled_data(cfg, keep_neutral=True)
    assert -1 in set(with_neutral["label"]) and len(with_neutral) > len(df)


def test_detects_common_amazon_column_names(tmp_path):
    cfg = make_cfg(tmp_path, n=50)
    pd.DataFrame({"reviewText": ["love it so much", "terrible, broke fast", "it is fine"], "overall": [5, 1, 3]}).to_csv(
        tmp_path / "data/raw/reviews.csv", index=False)
    df = load_labeled_data(cfg)
    assert df["label"].tolist() == [1, 0]


def test_reads_jsonl_and_incoming_batches(tmp_path):
    cfg = make_cfg(tmp_path, n=50)
    batch = pd.DataFrame({"text": ["works great every day"], "rating": [5]})
    (tmp_path / "data/incoming").mkdir(parents=True)
    batch.to_json(tmp_path / "data/incoming/batch.jsonl", orient="records", lines=True)
    df = load_labeled_data(cfg)
    assert "batch.jsonl" in set(df["source"])


def test_missing_data_gives_helpful_error(tmp_path):
    cfg = make_cfg(tmp_path, n=50)
    (tmp_path / "data/raw/reviews.csv").unlink()
    with pytest.raises(FileNotFoundError, match="generate-data"):
        load_labeled_data(cfg)


def test_unknown_columns_give_helpful_error(tmp_path):
    cfg = make_cfg(tmp_path, n=50)
    pd.DataFrame({"foo": ["a"], "bar": [1]}).to_csv(tmp_path / "data/raw/reviews.csv", index=False)
    with pytest.raises(KeyError, match="text column"):
        load_labeled_data(cfg)


def test_split_is_stratified_and_fingerprint_changes_with_data(cfg):
    df = load_labeled_data(cfg)
    train, test = split_data(df, cfg)
    assert abs(train["label"].mean() - test["label"].mean()) < 0.03
    assert data_fingerprint(df) == data_fingerprint(df.copy())
    assert data_fingerprint(df) != data_fingerprint(df.iloc[:-5])
