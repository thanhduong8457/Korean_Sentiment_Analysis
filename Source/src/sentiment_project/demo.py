"""Show LSTM and pretrained Transformer predictions for a Korean review."""

import json
import sys
from pathlib import Path

from .models import lstm, transformer


def main(run_dir, review):
    if not review.strip():
        raise ValueError("Provide a nonempty Korean movie review")
    run_dir = Path(run_dir).resolve()
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("mode") not in ("quick", "local", "full") or
            manifest.get("status") != "complete_validation_only" or
            not manifest.get("transformer", {}).get("pretrained")):
        raise ValueError("Demo requires a completed run with a pretrained Transformer")
    seed = manifest["config"]["seeds"][0]
    model, saved = lstm.load_checkpoint(run_dir / "checkpoints" / f"lstm_seed_{seed}.pt")
    l_label, l_probability = lstm.predict(model, saved["vocab"], [review])[0]
    t_label, t_probability = transformer.predict(
        run_dir / "checkpoints" / f"transformer_seed_{seed}", [review],
        max_length=manifest["config"]["transformer_max_length"])[0]
    label = {0: "negative", 1: "positive"}
    if manifest["mode"] != "full":
        print("Validation-only preview from a small run")
    print(f"LSTM: {label[l_label]} ({l_probability:.3f})")
    print(f"Transformer: {label[t_label]} ({t_probability:.3f})")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit("Usage: python -m sentiment_project.demo Source/results/<run> 'Korean review'")
    main(sys.argv[1], " ".join(sys.argv[2:]))
