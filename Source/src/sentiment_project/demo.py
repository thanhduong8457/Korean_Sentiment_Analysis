"""Show both predictions for one Korean review from a completed full run."""

import sys
from pathlib import Path

from . import lstm, transformer
from .final_evaluate import validate_full_run


def main(run_dir, review):
    if not review.strip():
        raise ValueError("Provide a nonempty Korean movie review")
    run_dir = Path(run_dir).resolve()
    manifest, _ = validate_full_run(run_dir)
    seed = manifest["config"]["seeds"][0]
    model, saved = lstm.load_checkpoint(run_dir / "checkpoints" / f"lstm_seed_{seed}.pt")
    l_label, l_confidence = lstm.predict(model, saved["vocab"], [review])[0]
    t_label, t_confidence = transformer.predict(run_dir / "checkpoints" / f"transformer_seed_{seed}",
                                                  [review], max_length=manifest["config"]["transformer_max_length"])[0]
    label = {0: "negative", 1: "positive"}
    print(f"LSTM: {label[l_label]} ({l_confidence:.3f})")
    print(f"Transformer: {label[t_label]} ({t_confidence:.3f})")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit("Usage: python -m sentiment_project.demo Source/results/<full-run> 'Korean review'")
    main(sys.argv[1], " ".join(sys.argv[2:]))
