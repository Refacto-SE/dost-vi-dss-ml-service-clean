import asyncio
from pathlib import Path

from app.ml.training.main import ChampionChallengerResult, ModelOutcome
from app.modules.retrain import service as retrain_service


def test_trigger_training_zips_after_completion(tmp_path: Path, monkeypatch) -> None:
    csv_path = tmp_path / "train.csv"
    csv_path.write_text("col\nvalue\n", encoding="utf-8")

    expected_result = ChampionChallengerResult(
        total_samples=123,
        min_samples_met=True,
        outcomes=[
            ModelOutcome(
                model_key="final",
                promoted=True,
                challenger_f1=0.9,
                champion_f1=0.8,
            )
        ],
    )

    zip_calls: list[Path] = []

    def fake_train_main() -> ChampionChallengerResult:
        return expected_result

    def fake_zip_train_csv(path: Path) -> None:
        zip_calls.append(path)

    monkeypatch.setattr(retrain_service, "train_main", fake_train_main)
    monkeypatch.setattr(retrain_service, "zip_train_csv", fake_zip_train_csv)

    return_code, champion_result, error_message = asyncio.run(
        retrain_service.trigger_training(project_root=tmp_path, csv_path=csv_path)
    )

    assert return_code == 0
    assert champion_result == expected_result
    assert error_message is None
    assert zip_calls == [csv_path]
