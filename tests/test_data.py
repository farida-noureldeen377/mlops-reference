from __future__ import annotations

from src.data.generate import generate_dataset
from src.data.split import train_test_split_leak_safe


def test_generate_dataset_shape_and_columns() -> None:
    df = generate_dataset(1000, 42)
    assert df.shape == (1000, 6)
    assert list(df.columns) == ["f0", "f1", "f2", "f3", "f4", "target"]


def test_generate_dataset_determinism() -> None:
    df_a = generate_dataset(500, 7)
    df_b = generate_dataset(500, 7)
    assert df_a.equals(df_b)


def test_split_stratification() -> None:
    df = generate_dataset(1000, 42)
    X_train, X_test, y_train, y_test = train_test_split_leak_safe(df, 0.2, 42)
    train_pos_rate = float(y_train.mean())
    test_pos_rate = float(y_test.mean())
    assert abs(train_pos_rate - test_pos_rate) < 0.05
