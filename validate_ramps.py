from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from policy import load_policy
from policy_benchmark import ramp_levels
from train_policy import evaluate_policy, train_policy


def select_policy(policy, validation, output, steps=180, interval=20,
                  mechanisms=False, balanced=False, combo=False, varied=False):
    if sum((mechanisms, balanced, combo, varied)) > 1:
        raise ValueError("Choose one validation mode")
    if steps < 1 or interval < 1 or not validation:
        raise ValueError("Expected positive steps, interval and validation levels")
    if output.exists():
        raise FileExistsError(output)
    seed = 2000000 if mechanisms else 300000
    if balanced:
        seed = 2400000
    if combo:
        seed = 3100000
    if varied:
        seed = 4100000
    best = evaluate_policy(policy, validation)
    best_step = 0
    torch.save(policy.state_dict(), output)
    print("Initial validation hits:", best)
    with TemporaryDirectory() as folder:
        checkpoint = Path(folder) / "progress.pt"
        for start in range(0, steps, interval):
            scores = train_policy(policy, steps=steps, seed=seed,
                                  ramps=not (mechanisms or balanced or combo or varied),
                                  mechanisms=mechanisms, balanced=balanced, combo=combo,
                                  varied=varied,
                                  checkpoint=checkpoint, resume=start > 0, stop_after=interval)
            hits = evaluate_policy(policy, validation)
            print("Step", len(scores), "validation hits", hits)
            if hits > best:
                best = hits
                best_step = len(scores)
                torch.save(policy.state_dict(), output)
    return best_step, best


def main():
    torch.set_num_threads(2)
    output = Path("validated_policy.pt")
    validation = ramp_levels(910000, 200)
    step, hits = select_policy(load_policy("mixed_policy.pt"), validation, output)
    print("Selected step", step, "validation", hits, "/", len(validation))
    test = ramp_levels(920000, 400)
    for path in ("shot_policy.pt", "mixed_policy.pt", "ramp_policy.pt", output):
        print(path, "test hits", evaluate_policy(load_policy(path), test), "/", len(test))


if __name__ == "__main__":
    main()
