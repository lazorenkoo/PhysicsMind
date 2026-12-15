from experiments import save_run, training_series
from plot_training import plot_training


def test_training_plot(tmp_path):
    db = tmp_path / "runs.sqlite3"
    for epoch, hits in [(20, 9), (10, 4)]:
        save_run(f"run/{epoch}.pt", epoch, 42, 0.003, 256, "test",
                 hits, 10, 2, 0.15, db)

    figure = plot_training(training_series(db))
    model, random, fixed = figure.axes[0].lines
    assert list(model.get_xdata()) == [10, 20]
    assert list(model.get_ydata()) == [0.4, 0.9]
    assert list(random.get_ydata()) == [0.15, 0.15]
    assert list(fixed.get_ydata()) == [0.2, 0.2]

    output = tmp_path / "training.png"
    figure.savefig(output)
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_single_checkpoint(tmp_path):
    db = tmp_path / "runs.sqlite3"
    save_run("model.pt", 5, 42, 0.003, 256, "test", 0, 10, 1, 0.2, db)
    figure = plot_training(training_series(db))
    axis = figure.axes[0]
    assert list(axis.get_xticks()) == [5]
    assert list(axis.lines[0].get_ydata()) == [0]
