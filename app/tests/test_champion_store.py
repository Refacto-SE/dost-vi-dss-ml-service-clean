from pathlib import Path

from app.ml.training.champion_store import (
    challenger_wins,
    read_champion_metrics,
    write_champion_metrics,
)


def test_no_champion_always_wins() -> None:
    assert challenger_wins(
        challenger_f1=0.6,
        champion_metrics=None,
        threshold=1.0,
        total_samples=120,
        min_samples=100,
    )


def test_min_samples_not_met() -> None:
    assert not challenger_wins(
        challenger_f1=0.95,
        champion_metrics={"best_f1_weighted": 0.5},
        threshold=1.0,
        total_samples=50,
        min_samples=100,
    )


def test_challenger_better_score() -> None:
    assert challenger_wins(
        challenger_f1=0.81,
        champion_metrics={"best_f1_weighted": 0.8},
        threshold=1.0,
        total_samples=150,
        min_samples=100,
    )


def test_challenger_worse_score() -> None:
    assert not challenger_wins(
        challenger_f1=0.79,
        champion_metrics={"best_f1_weighted": 0.8},
        threshold=1.0,
        total_samples=150,
        min_samples=100,
    )


def test_threshold_respected() -> None:
    assert not challenger_wins(
        challenger_f1=0.7919,
        champion_metrics={"best_f1_weighted": 0.8},
        threshold=0.99,
        total_samples=150,
        min_samples=100,
    )


def test_write_then_read(tmp_path: Path) -> None:
    metrics = {
        "best_f1_weighted": 0.812,
        "best_model": "RandomForest",
        "train_samples": 120,
    }

    write_champion_metrics(tmp_path, metrics)
    loaded = read_champion_metrics(tmp_path)

    assert loaded == metrics
