import argparse
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

from experiments import training_series


def plot_training(rows):
    epochs = [row["epochs"] for row in rows]
    rates = [row["hits"] / row["total"] for row in rows]
    last = rows[-1]
    fixed = last["fixed_hits"] / last["total"]
    random = last["random_rate"]

    fig = Figure(figsize=(9, 5), layout="constrained")
    ax = fig.subplots()
    ax.set_title(f"First-shot wins on {last['total']} test levels", loc="left", pad=14)
    ax.set_xlabel("Training epoch")
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    if len(epochs) <= 10:
        ax.set_xticks(epochs)
    else:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y", color="#e2e8f0")
    ax.spines[["top", "right"]].set_visible(False)
    ax.plot(epochs, rates, "o-", color="#0369a1", lw=2.5, label=f"Model (last) {rates[-1]:.1%}")
    ax.axhline(random, color="#a85508", ls="--", label=f"Random (expected) {random:.1%}")
    ax.axhline(fixed, color="#475569", ls=":", lw=2, label=f"Fixed tilt {fixed:.1%}")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot first-shot wins by epoch")
    parser.add_argument("--id", type=int, help="Checkpoint ID from experiments.py")
    args = parser.parse_args()
    try:
        rows = training_series(run_id=args.id)
    except ValueError as error:
        parser.error(str(error))

    output = Path("charts") / f"training-{rows[-1]['id']}.png"
    output.parent.mkdir(exist_ok=True)
    plot_training(rows).savefig(output, dpi=140)
    print(output)
