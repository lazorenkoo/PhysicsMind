import pytest
import torch

from dataset import save_examples, split_levels
from model import load_model
from train import train


def test_checkpoints(tmp_path):
    data = tmp_path / "train.npz"
    levels, _ = split_levels(2, 1)
    save_examples(data, levels)
    model = train(data, epochs=3, checkpoint_dir=tmp_path, interval=2)
    files = sorted(tmp_path.glob("*.pt"))
    assert [file.name for file in files] == ["epoch-0002.pt", "epoch-0003.pt"]
    restored = load_model(files[-1])
    torch.testing.assert_close(restored.state_dict(), model.state_dict())

    with pytest.raises(FileExistsError):
        train(data, epochs=2, checkpoint_dir=tmp_path)


def test_history(tmp_path, capsys):
    from experiments import history, save_run, show_history

    database = tmp_path / "runs.sqlite3"
    assert history(database) == []
    assert not database.exists()
    for epoch in (10, 20):
        save_run(f"{epoch}.pt", epoch, 42, 0.003, 256, "example", 7, 10, 2, 0.15, database)

    assert [row["epochs"] for row in history(database)] == [20, 10]
    show_history(database)
    output = capsys.readouterr().out
    assert "70.0%" in output and "20.0%" in output and "15.0%" in output


def test_experiment_versions(tmp_path):
    from hashlib import sha256
    from pathlib import Path

    from benchmark import run_experiment
    from evaluate import evaluate, evaluate_fixed
    from experiments import history

    train_file = tmp_path / "train.npz"
    test_file = tmp_path / "test.npz"
    database = tmp_path / "runs.sqlite3"
    training, testing = split_levels(3, 2)
    save_examples(train_file, training)
    save_examples(test_file, testing)

    folder = run_experiment(
        train_file, test_file, epochs=3, interval=2, seed=7,
        learning_rate=0.01, batch_size=64, output=tmp_path, database=database,
    )
    rows = history(database)
    assert [row["epochs"] for row in rows] == [3, 2]
    fixed, total = evaluate_fixed(test_file)
    for row in rows:
        path = Path(row["weights"])
        assert path.parent == folder
        assert row["test_id"] == sha256(test_file.read_bytes()).hexdigest()
        assert row["seed"] == 7
        assert row["learning_rate"] == 0.01
        assert row["batch_size"] == 64
        assert row["fixed_hits"] == fixed
        assert row["total"] == total == 2
        hits, _, rate = evaluate(load_model(path), test_file)
        assert row["hits"] == hits
        assert row["random_rate"] == pytest.approx(rate)


def test_overlapping_levels(tmp_path):
    from benchmark import run_experiment

    levels, _ = split_levels(2, 1)
    training = tmp_path / "train.npz"
    testing = tmp_path / "test.npz"
    save_examples(training, levels)
    save_examples(testing, [(levels[0][0], 999)])
    with pytest.raises(ValueError, match="overlap"):
        run_experiment(training, testing, epochs=1, output=tmp_path,
                       database=tmp_path / "runs.sqlite3")


def test_training_series(tmp_path):
    from experiments import save_run, training_series

    db = tmp_path / "runs.sqlite3"
    for folder, epoch, test_id in [("a", 20, "x"), ("a", 10, "x"),
                                   ("a", 30, "y"), ("b", 10, "x")]:
        save_run(f"{folder}/{epoch}.pt", epoch, 42, 0.003, 256, test_id, 7, 10, 2, 0.15, db)

    assert [row["id"] for row in training_series(db)] == [4]
    assert [row["id"] for row in training_series(db, 1)] == [2, 1]
    with pytest.raises(ValueError, match="Unknown"):
        training_series(db, 99)


def test_missing_experiment_history(tmp_path):
    from experiments import training_series

    database = tmp_path / "missing.sqlite3"
    with pytest.raises(ValueError, match="No experiments yet"):
        training_series(database)
    assert not database.exists()
