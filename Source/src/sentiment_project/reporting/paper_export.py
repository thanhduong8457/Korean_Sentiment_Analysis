"""Export a completed validation run to the LaTeX draft."""

import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path


SOURCE = Path(__file__).resolve().parents[3]
SUBMISSION = SOURCE.parent / "submission"


def export(run_dir):
    run_dir = Path(run_dir).resolve()
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete_validation_only":
        raise ValueError("Only completed validation runs can be exported")
    (SUBMISSION / "tables").mkdir(parents=True, exist_ok=True)
    for name, expected in manifest["split_sha256"].items():
        actual = hashlib.sha256((SOURCE / "data" / f"{name}.tsv").read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"{name} split has changed since the run")
    config = manifest["config"]
    with (run_dir / "lstm_learning_curve_runs.csv").open(encoding="utf-8", newline="") as file:
        runs = list(csv.DictReader(file))
    expected = {(str(seed), str(size)) for seed in config["seeds"] for size in config["train_sizes"]}
    if {(row["seed"], row["train_size"]) for row in runs} != expected or len(runs) != len(expected):
        raise ValueError("Learning-curve run grid is incomplete")
    with (run_dir / "lstm_learning_curve_summary.csv").open(encoding="utf-8", newline="") as file:
        summary = list(csv.DictReader(file))
    if {int(row["train_size"]) for row in summary} != set(config["train_sizes"]):
        raise ValueError("Learning-curve summary is incomplete")
    for row in summary:
        group = [item for item in runs if item["train_size"] == row["train_size"]]
        for metric in ("val_accuracy", "val_macro_f1"):
            values = [float(item[metric]) for item in group]
            if abs(statistics.mean(values) - float(row[f"mean_{metric}"])) > 0.0001 or abs(statistics.stdev(values) - float(row[f"sd_{metric}"])) > 0.0001:
                raise ValueError(f"Learning-curve summary disagrees with runs for {row['train_size']}")
    gru_summary = []
    if "gru" in manifest.get("stages", []):
        with (run_dir / "gru_learning_curve_runs.csv").open(encoding="utf-8", newline="") as file:
            gru_runs = list(csv.DictReader(file))
        with (run_dir / "gru_learning_curve_summary.csv").open(encoding="utf-8", newline="") as file:
            gru_summary = list(csv.DictReader(file))
        if len(gru_runs) != len(expected) or {(row["seed"], row["train_size"]) for row in gru_runs} != expected:
            raise ValueError("GRU run grid is incomplete")
        if {int(row["train_size"]) for row in gru_summary} != set(config["train_sizes"]):
            raise ValueError("GRU summary is incomplete")
        for row in gru_summary:
            group = [item for item in gru_runs if item["train_size"] == row["train_size"]]
            for metric in ("val_accuracy", "val_macro_f1"):
                values = [float(item[metric]) for item in group]
                if abs(statistics.mean(values) - float(row[f"mean_{metric}"])) > 0.0001 or abs(statistics.stdev(values) - float(row[f"sd_{metric}"])) > 0.0001:
                    raise ValueError(f"GRU summary disagrees with runs for {row['train_size']}")
    transformer_summary = []
    if manifest["mode"] == "full" or manifest.get("transformer", {}).get("pretrained"):
        if not manifest.get("transformer", {}).get("pretrained"):
            raise ValueError("Run lacks pretrained Transformer results")
        with (run_dir / "transformer_runs.csv").open(encoding="utf-8", newline="") as file:
            transformer_runs = list(csv.DictReader(file))
        with (run_dir / "transformer_summary.csv").open(encoding="utf-8", newline="") as file:
            transformer_summary = list(csv.DictReader(file))
        if len(transformer_runs) != len(expected) or {(row["seed"], row["train_size"]) for row in transformer_runs} != expected:
            raise ValueError("Transformer run grid is incomplete")
        if {int(row["train_size"]) for row in transformer_summary} != set(config["train_sizes"]):
            raise ValueError("Transformer summary is incomplete")
        for row in transformer_summary:
            group = [item for item in transformer_runs if item["train_size"] == row["train_size"]]
            for metric in ("val_accuracy", "val_macro_f1"):
                values = [float(item[metric]) for item in group]
                if abs(statistics.mean(values) - float(row[f"mean_{metric}"])) > 0.0001 or abs(statistics.stdev(values) - float(row[f"sd_{metric}"])) > 0.0001:
                    raise ValueError(f"Transformer summary disagrees with runs for {row['train_size']}")
    baseline = json.loads((run_dir / "baseline.json").read_text(encoding="utf-8"))
    pilot = json.loads((run_dir / "pilot.json").read_text(encoding="utf-8"))
    table = [
        "\\begin{table}[t]",
        "\\caption{Validation results from the completed " + manifest["mode"] + " run. Neural cells are mean $\\pm$ sample standard deviation over " + str(len(config["seeds"])) + " seeds; the baseline uses all 8,000 training reviews.}",
        "\\label{tab:validation}",
        "\\centering\\footnotesize",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "Method & Train $n$ & Epochs & Accuracy & Macro-F1 \\\\",
        "\\midrule",
        f"Naive Bayes & 8,000 & -- & {baseline['val_accuracy']:.4f} & {baseline['val_macro_f1']:.4f} \\\\",
    ]
    for row in sorted(summary, key=lambda item: int(item["train_size"])):
        accuracy = f"{float(row['mean_val_accuracy']):.4f}$\\pm${float(row['sd_val_accuracy']):.4f}"
        f1 = f"{float(row['mean_val_macro_f1']):.4f}$\\pm${float(row['sd_val_macro_f1']):.4f}"
        table.append(f"Character LSTM & {int(row['train_size']):,} & {config['epochs']} & {accuracy} & {f1} \\\\")
    for row in sorted(gru_summary, key=lambda item: int(item["train_size"])):
        accuracy = f"{float(row['mean_val_accuracy']):.4f}$\\pm${float(row['sd_val_accuracy']):.4f}"
        f1 = f"{float(row['mean_val_macro_f1']):.4f}$\\pm${float(row['sd_val_macro_f1']):.4f}"
        table.append(f"Character GRU & {int(row['train_size']):,} & {config['epochs']} & {accuracy} & {f1} \\\\")
    for row in sorted(transformer_summary, key=lambda item: int(item["train_size"])):
        accuracy = f"{float(row['mean_val_accuracy']):.4f}$\\pm${float(row['sd_val_accuracy']):.4f}"
        f1 = f"{float(row['mean_val_macro_f1']):.4f}$\\pm${float(row['sd_val_macro_f1']):.4f}"
        table.append(f"KLUE BERT & {int(row['train_size']):,} & {config['transformer_epochs']} & {accuracy} & {f1} \\\\")
    table += ["\\bottomrule", "\\end{tabular}", "\\end{table}", "",
              f"The separate pilot (1,000 training and 200 validation reviews, seed {pilot['seed']}) reached validation accuracy {pilot['val_accuracy']:.4f} and macro-F1 {pilot['val_macro_f1']:.4f} at its best epoch ({pilot['best_epoch']}). It is excluded from Table~\\ref{{tab:validation}} because its validation sample differs.", ""]
    (SUBMISSION / "tables" / "validation_results.tex").write_text("\n".join(table), encoding="utf-8")
    epoch_label = "epoch" if config["epochs"] == 1 else "epochs"
    provenance = ["# Results provenance", "", f"Source run: `Source/results/{run_dir.name}/`", "",
                  f"Status: `{manifest['status']}`; mode: `{manifest['mode']}`; device: `{manifest['device']}`.",
                  f"Configuration: {config['epochs']} {epoch_label}; sizes {config['train_sizes']}; seeds {config['seeds']}.",
                  f"Dataset manifest SHA-256: `{manifest['dataset_manifest_sha256']}`." if manifest.get("dataset_manifest_sha256") else "Dataset manifest hash was not recorded by this run.",
                  "The table comes from `baseline.json`, `pilot.json`, and the model learning-curve CSVs in that run.",
                  ("Validation includes pretrained KLUE BERT; held-out test scoring is separate." if transformer_summary else
                   "Legacy quick validation only; its Transformer unit test uses random synthetic weights and supplies no research score."), ""]
    final_dir = run_dir / "final_test"
    final_manifest = final_dir / "manifest.json"
    if final_manifest.exists() and json.loads(final_manifest.read_text(encoding="utf-8")).get("status") == "complete":
        with (final_dir / "summary.csv").open(encoding="utf-8", newline="") as file:
            final_summary = list(csv.DictReader(file))
        with (final_dir / "metrics.csv").open(encoding="utf-8", newline="") as file:
            final_metrics = list(csv.DictReader(file))
        with (final_dir / "subgroups.csv").open(encoding="utf-8", newline="") as file:
            subgroup_rows = list(csv.DictReader(file))
        test_table = ["\\begin{table}[t]", f"\\caption{{Held-out test results on the same 2,000 reviews. Neural rows summarize {len(config['seeds'])} seeds. Times are seconds on the run device.}}",
                      "\\centering\\footnotesize", "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{lrrrr}", "\\toprule",
                      "Method & Accuracy & Macro-F1 & Train s & Infer s \\\\ ", "\\midrule"]
        for row in final_summary:
            accuracy = f"{float(row['mean_accuracy']):.4f}" + (f"$\\pm${float(row['sd_accuracy']):.4f}" if row['sd_accuracy'] else "")
            f1 = f"{float(row['mean_macro_f1']):.4f}" + (f"$\\pm${float(row['sd_macro_f1']):.4f}" if row['sd_macro_f1'] else "")
            test_table.append(f"{row['model']} & {accuracy} & {f1} & {float(row['mean_train_seconds']):.1f} & {float(row['mean_test_infer_seconds']):.2f} \\\\")
        test_table += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
        for name in (("LSTM", "GRU", "Transformer") if gru_summary else ("LSTM", "Transformer")):
            first = next(row for row in final_metrics if row["model"] == name)
            test_table.append(f"For {name} seed {first['seed']}, the confusion matrix (true class by predicted class) is $[[{first['tn']},{first['fp']}],[{first['fn']},{first['tp']}]]$.")
        test_table.append("Subgroup counts and macro-F1 (mean across seeds) are descriptive; lexical cues can misclassify reviews.")
        for group in ("negation", "contrast", "both", "neither"):
            items = [row for row in subgroup_rows if row["group"] == group]
            if items:
                n = int(items[0]["n"])
                scores = [(name, statistics.mean(float(row["macro_f1"]) for row in items if row["model"] == name))
                          for name in (("LSTM", "GRU", "Transformer") if gru_summary else ("LSTM", "Transformer"))]
                test_table.append(f"{group.capitalize()} ($n={n}$): " +
                                  ", ".join(f"{name} {score:.4f}" for name, score in scores) + " macro-F1.")
        test_table.append("Manual interpretation of the 40 sampled error candidates is pending annotation.")
        (SUBMISSION / "tables" / "test_results.tex").write_text("\n".join(test_table) + "\n", encoding="utf-8")
        provenance.append("Final test: `final_test/` contains metrics, confusion counts, timings, subgroup scores, and 40 error candidates. Manual review pending.")
        export_stage = "final_test"
    else:
        (SUBMISSION / "tables" / "test_results.tex").write_text("No held-out test result is available from the exported validation run.\n", encoding="utf-8")
        provenance.append("The held-out test split was audited for overlap but not scored.")
        export_stage = "validation_only"
    provenance += ["", "## Split SHA-256", ""]
    provenance += [f"- `{name}.tsv`: `{digest}`" for name, digest in manifest["split_sha256"].items()]
    (SUBMISSION / "RESULTS_PROVENANCE.md").write_text("\n".join(provenance) + "\n", encoding="utf-8")
    (SUBMISSION / "export_status.json").write_text(json.dumps({"run": run_dir.name, "mode": manifest["mode"], "status": export_stage}, indent=2) + "\n", encoding="utf-8")
    print(f"Exported paper results from {run_dir}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m sentiment_project.reporting.paper_export Source/results/<run-id>")
    export(sys.argv[1])
