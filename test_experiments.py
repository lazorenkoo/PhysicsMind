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
