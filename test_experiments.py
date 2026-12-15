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
