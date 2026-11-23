#!/usr/bin/env python3
"""Generate validation figures, appendix tables, and the presentation deck."""

import argparse
import csv
import hashlib
import json
import os
import statistics
import sys
import tempfile
from collections import Counter
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "sentiment-matplotlib"))

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "Source"
SUBMISSION = ROOT / "submission"
FIGURES = SUBMISSION / "figures"
ARTIFACTS = SUBMISSION / "result_artifacts"
sys.path.insert(0, str(SOURCE / "src"))

NAVY = "#123044"
TEAL = "#087D7B"
GOLD = "#B77829"
INK = "#243746"
SLATE = "#50606A"
GRID = "#D5DEDF"
PALE_TEAL = "#DDEDEB"
PAPER = "#F8FAF9"
WHITE = "#FFFFFF"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_figure(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=220, bbox_inches="tight", facecolor=PAPER)
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", facecolor=PAPER)
    plt.close(fig)


def style_axis(ax, ylabel=None):
    ax.set_facecolor(PAPER)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(SLATE)
    ax.tick_params(colors=SLATE, labelsize=10)
    ax.grid(axis="y", color=GRID, linewidth=0.8, alpha=0.75)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK, fontsize=11, weight="bold")


def grouped(rows):
    output = {}
    for row in rows:
        output[(int(row["seed"]), int(row["train_size"]))] = row
    return output


def summarize(lstm_rows, transformer_rows):
    lstm = grouped(lstm_rows)
    transformer = grouped(transformer_rows)
    seeds = sorted({seed for seed, _ in lstm})
    sizes = sorted({size for _, size in lstm})
    summary = []
    for size in sizes:
        l_f1 = [float(lstm[seed, size]["val_macro_f1"]) for seed in seeds]
        t_f1 = [float(transformer[seed, size]["val_macro_f1"]) for seed in seeds]
        gaps = [t - l for t, l in zip(t_f1, l_f1)]
        l_time = [float(lstm[seed, size]["train_seconds"]) for seed in seeds]
        t_time = [float(transformer[seed, size]["train_seconds"]) for seed in seeds]
        summary.append({
            "size": size,
            "lstm_mean": statistics.mean(l_f1),
            "lstm_sd": statistics.stdev(l_f1),
            "bert_mean": statistics.mean(t_f1),
            "bert_sd": statistics.stdev(t_f1),
            "gap_mean": statistics.mean(gaps),
            "gap_sd": statistics.stdev(gaps),
            "lstm_time": statistics.mean(l_time),
            "bert_time": statistics.mean(t_time),
        })
    return seeds, sizes, summary, lstm, transformer


def learning_curve(summary, baseline):
    sizes = [row["size"] for row in summary]
    x = np.arange(len(sizes))
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    style_axis(ax, "Validation macro-F1")
    ax.errorbar(x, [row["lstm_mean"] for row in summary],
                yerr=[row["lstm_sd"] for row in summary], color=GOLD,
                marker="o", markersize=7, linewidth=2.4, capsize=4, label="Character LSTM")
    ax.errorbar(x, [row["bert_mean"] for row in summary],
                yerr=[row["bert_sd"] for row in summary], color=TEAL,
                marker="s", markersize=7, linewidth=2.4, capsize=4, label="KLUE BERT")
    ax.axhline(baseline, color=NAVY, linestyle="--", linewidth=1.8,
               label=f"Naive Bayes at 8,000 ({baseline:.3f})")
    ax.set_xticks(x, [f"{size:,}" for size in sizes])
    ax.set_xlabel("Labeled training reviews", color=INK, fontsize=11, weight="bold")
    ax.set_ylim(0.58, 0.90)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.set_title("Pretraining provides a large head start; more data helps both models",
                 loc="left", color=NAVY, fontsize=14, weight="bold", pad=12)
    for position, row in zip(x, summary):
        ax.annotate(f"{row['bert_mean']:.3f}", (position, row["bert_mean"]),
                    xytext=(0, 10), textcoords="offset points", ha="center", color=TEAL, fontsize=8)
        ax.annotate(f"{row['lstm_mean']:.3f}", (position, row["lstm_mean"]),
                    xytext=(0, -16), textcoords="offset points", ha="center", color=GOLD, fontsize=8)
    fig.tight_layout()
    save_figure(fig, "learning_curve_full")


def gap_curve(summary):
    sizes = [row["size"] for row in summary]
    x = np.arange(len(sizes))
    gap = np.array([row["gap_mean"] * 100 for row in summary])
    sd = np.array([row["gap_sd"] * 100 for row in summary])
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    style_axis(ax, "BERT advantage (macro-F1 points)")
    ax.fill_between(x, gap - sd, gap + sd, color=PALE_TEAL, alpha=0.9,
                    label="±1 SD of paired gaps")
    ax.plot(x, gap, color=TEAL, marker="o", markersize=8, linewidth=2.6)
    ax.axhline(0, color=NAVY, linewidth=1)
    ax.set_xticks(x, [f"{size:,}" for size in sizes])
    ax.set_xlabel("Labeled training reviews", color=INK, fontsize=11, weight="bold")
    ax.set_ylim(0, max(gap + sd) + 3)
    for position, value in zip(x, gap):
        ax.annotate(f"+{value:.1f}", (position, value), xytext=(0, 10),
                    textcoords="offset points", ha="center", color=TEAL, fontsize=10, weight="bold")
    ax.set_title("The gap narrows with data, but does not close",
                 loc="left", color=NAVY, fontsize=14, weight="bold", pad=12)
    ax.text(0.99, 0.95, f"Gap reduction: {gap[0] - gap[-1]:.1f} points",
            transform=ax.transAxes, ha="right", va="top", color=GOLD, fontsize=11, weight="bold")
    fig.tight_layout()
    save_figure(fig, "paired_gap_full")


def speed_quality(summary, baseline):
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    style_axis(ax, "Validation macro-F1")
    for key, label, color, marker in (("lstm", "Character LSTM", GOLD, "o"),
                                       ("bert", "KLUE BERT", TEAL, "s")):
        times = [row[f"{key}_time"] for row in summary]
        scores = [row[f"{key}_mean"] for row in summary]
        ax.plot(times, scores, color=color, marker=marker, markersize=7, linewidth=2.2, label=label)
        for time_value, score, row in zip(times, scores, summary):
            ax.annotate(f"{row['size'] // 1000}k" if row["size"] >= 1000 else "500",
                        (time_value, score), xytext=(5, 5), textcoords="offset points",
                        color=color, fontsize=8)
    ax.axhline(baseline, color=NAVY, linestyle="--", linewidth=1.7,
               label=f"Naive Bayes ({baseline:.3f})")
    ax.set_xlabel("Mean training + validation time per configuration (seconds)",
                  color=INK, fontsize=11, weight="bold")
    ax.set_ylim(0.58, 0.90)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("On this GPU, higher BERT quality costs modest extra run time",
                 loc="left", color=NAVY, fontsize=14, weight="bold", pad=12)
    fig.tight_layout()
    save_figure(fig, "speed_quality_full")


def pipeline_figure():
    fig, ax = plt.subplots(figsize=(10, 2.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.8)
    ax.axis("off")
    ax.set_facecolor(PAPER)
    boxes = [
        (0.2, "Fixed splits", "8k train\n2k validation\n2k test"),
        (2.2, "Nested samples", "5 sizes × 5 seeds\nsame validation"),
        (4.2, "Train systems", "Naive Bayes\nLSTM · KLUE BERT"),
        (6.2, "Select", "best validation\nmacro-F1 checkpoint"),
        (8.2, "One-time gate", "freeze settings\nthen open test"),
    ]
    for i, (x, title, detail) in enumerate(boxes):
        fill = PALE_TEAL if i == 3 else WHITE
        edge = GOLD if i == 4 else TEAL
        patch = FancyBboxPatch((x, 0.65), 1.55, 1.45,
                               boxstyle="round,pad=0.05,rounding_size=0.08",
                               facecolor=fill, edgecolor=edge, linewidth=1.8)
        ax.add_patch(patch)
        ax.text(x + 0.775, 1.62, title, ha="center", va="center",
                color=NAVY, fontsize=10, weight="bold")
        ax.text(x + 0.775, 1.12, detail, ha="center", va="center",
                color=SLATE, fontsize=8.5, linespacing=1.35)
        if i < len(boxes) - 1:
            ax.add_patch(FancyArrowPatch((x + 1.58, 1.37), (x + 1.95, 1.37),
                                         arrowstyle="-|>", mutation_scale=12,
                                         color=TEAL, linewidth=1.5))
    ax.text(0.2, 2.55, "Evidence flow: learn on train, choose on validation, protect the held-out test",
            color=NAVY, fontsize=13, weight="bold", va="top")
    fig.tight_layout()
    save_figure(fig, "experiment_pipeline")


def confusion_figure(confusions):
    models = ("LSTM", "KLUE BERT")
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9))
    for ax, model in zip(axes, models):
        rows = [row for row in confusions if row["model"] == model]
        matrix = np.array([[statistics.mean(float(row["tn"]) for row in rows),
                            statistics.mean(float(row["fp"]) for row in rows)],
                           [statistics.mean(float(row["fn"]) for row in rows),
                            statistics.mean(float(row["tp"]) for row in rows)]])
        percentages = matrix / 1000 * 100
        ax.imshow(percentages, cmap="BuGn", vmin=0, vmax=100)
        for i in range(2):
            for j in range(2):
                color = WHITE if percentages[i, j] > 55 else NAVY
                ax.text(j, i, f"{percentages[i, j]:.1f}%\n({matrix[i, j]:.0f})",
                        ha="center", va="center", fontsize=12, weight="bold", color=color)
        ax.set_xticks((0, 1), ("Pred. negative", "Pred. positive"), fontsize=9)
        ax.set_yticks((0, 1), ("True negative", "True positive"), fontsize=9)
        ax.set_title(f"{model} · 8,000 reviews", color=NAVY, fontsize=12, weight="bold")
        ax.tick_params(length=0)
    fig.suptitle("Validation confusion patterns averaged across five seeds",
                 x=0.02, ha="left", color=NAVY, fontsize=14, weight="bold")
    fig.tight_layout()
    save_figure(fig, "validation_confusions_full")


def validation_confusions(run_dir, manifest, device):
    output = ARTIFACTS / "full_validation_confusions.csv"
    predictions_output = ARTIFACTS / "validation_predictions.csv"
    provenance_output = ARTIFACTS / "manifest.json"
    if output.exists() and predictions_output.exists() and provenance_output.exists():
        rows = read_csv(output)
        provenance = json.loads(provenance_output.read_text(encoding="utf-8"))
        if ({int(row["seed"]) for row in rows} == set(manifest["config"]["seeds"])
                and provenance.get("source_run") == run_dir.name):
            return rows
    from sentiment_project.evaluation.final_evaluate import lstm_predictions, transformer_predictions
    from sentiment_project.models import baseline

    validation = baseline.load("validation")
    gold = [int(row["label"]) for row in validation]
    review_ids = [row["id"] for row in validation]
    rows = []
    prediction_rows = []
    for seed in manifest["config"]["seeds"]:
        outputs = {
            "LSTM": lstm_predictions(run_dir / "checkpoints" / f"lstm_seed_{seed}.pt", validation, device)[0],
            "KLUE BERT": transformer_predictions(
                run_dir / "checkpoints" / f"transformer_seed_{seed}", validation,
                manifest["config"]["transformer_batch_size"],
                manifest["config"]["transformer_max_length"], device)[0],
        }
        for model, predictions in outputs.items():
            counts = Counter(zip(gold, predictions))
            rows.append({"model": model, "seed": seed, "tn": counts[0, 0], "fp": counts[0, 1],
                         "fn": counts[1, 0], "tp": counts[1, 1]})
            prediction_rows.extend({"model": model, "protocol": "full-grid 8,000-review checkpoint",
                                    "seed": seed, "review_id": review_id, "gold": target,
                                    "predicted": int(prediction)}
                                   for review_id, target, prediction in zip(review_ids, gold, predictions))
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with predictions_output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=prediction_rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(prediction_rows)
    return rows


def export_legacy_artifacts(run_dir, manifest, summary, baseline, lstm_rows,
                            transformer_rows, confusions, tuning_dir, tuning_manifest):
    """Keep the legacy result bundle synchronized with the current full run."""
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    baseline_record = json.loads((run_dir / "baseline.json").read_text(encoding="utf-8"))
    metric_rows = [{"model": "Naive Bayes", "seed": "--", "train_size": 8000,
                    "best_epoch": "--", "val_accuracy": baseline_record["val_accuracy"],
                    "val_macro_f1": baseline, "train_seconds": "--"}]
    for model, source in (("LSTM", lstm_rows), ("KLUE BERT", transformer_rows)):
        metric_rows.extend({"model": model, "seed": row["seed"], "train_size": row["train_size"],
                            "best_epoch": row["best_epoch"], "val_accuracy": row["val_accuracy"],
                            "val_macro_f1": row["val_macro_f1"],
                            "train_seconds": row["train_seconds"]} for row in source)
    with (ARTIFACTS / "validation_metrics.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=metric_rows[0].keys(), lineterminator="\n")
        writer.writeheader(); writer.writerows(metric_rows)

    curve_coordinates = lambda key, sd: " ".join(
        f"({row['size']},{row[key]:.6f}) +- (0,{row[sd]:.6f})" for row in summary)
    learning_tex = "\n".join([
        r"\begin{figure}[t]", r"\centering", r"\begin{tikzpicture}",
        r"\begin{axis}[width=\columnwidth,height=5.2cm,xmode=log,log basis x=2,xmin=450,xmax=9000,ymin=0.58,ymax=0.90,xtick={500,1000,2000,4000,8000},xticklabels={500,1000,2000,4000,8000},xlabel={Labeled training reviews},ylabel={Validation macro-F1},grid=major]",
        r"\addplot+[orange,mark=*,error bars/.cd,y dir=both,y explicit] coordinates {" + curve_coordinates("lstm_mean", "lstm_sd") + r"};\addlegendentry{Character LSTM}",
        r"\addplot+[teal,mark=square*,error bars/.cd,y dir=both,y explicit] coordinates {" + curve_coordinates("bert_mean", "bert_sd") + r"};\addlegendentry{KLUE BERT}",
        rf"\addplot[black,dashed,domain=450:9000] {{{baseline:.6f}}};\addlegendentry{{Naive Bayes at 8,000}}",
        r"\end{axis}\end{tikzpicture}",
        r"\caption{Completed five-seed validation learning curves. Error bars are sample standard deviations.}",
        r"\label{fig:learning-legacy}\end{figure}", ""])
    (ARTIFACTS / "learning_curve.tex").write_text(learning_tex, encoding="utf-8")

    time_coordinates = lambda key: " ".join(f"({row['size']},{row[key]:.4f})" for row in summary)
    training_tex = "\n".join([
        r"\begin{figure}[t]\centering\begin{tikzpicture}",
        r"\begin{axis}[width=\columnwidth,height=4.8cm,xmode=log,log basis x=2,xtick={500,1000,2000,4000,8000},xticklabels={500,1000,2000,4000,8000},xlabel={Labeled training reviews},ylabel={Mean training + validation time (s)},grid=major]",
        r"\addplot+[orange,mark=*] coordinates {" + time_coordinates("lstm_time") + r"};\addlegendentry{Character LSTM}",
        r"\addplot+[teal,mark=square*] coordinates {" + time_coordinates("bert_time") + r"};\addlegendentry{KLUE BERT}",
        r"\end{axis}\end{tikzpicture}\caption{Mean runtime per configuration over five seeds on the RTX 5060 Ti.}\label{fig:runtime-legacy}\end{figure}", ""])
    (ARTIFACTS / "training_time.tex").write_text(training_tex, encoding="utf-8")

    first, last = summary[0], summary[-1]
    (ARTIFACTS / "local_gap.tex").write_text(
        f"{first['gap_mean']*100:.2f} points at 500; {last['gap_mean']*100:.2f} points at 8,000\n",
        encoding="utf-8")
    matrix_lines = [r"\begin{table}[t]", r"\caption{Mean validation confusion counts at 8,000 reviews across five seeds.}",
                    r"\label{tab:confusion-legacy}\centering\begin{tabular}{lrrrr}\toprule",
                    r"Model & TN & FP & FN & TP \\\midrule"]
    for model in ("LSTM", "KLUE BERT"):
        model_rows = [row for row in confusions if row["model"] == model]
        values = [statistics.mean(float(row[key]) for row in model_rows) for key in ("tn", "fp", "fn", "tp")]
        matrix_lines.append(f"{model} & " + " & ".join(f"{value:.0f}" for value in values) + r" \\")
    matrix_lines += [r"\bottomrule\end{tabular}\end{table}", ""]
    confusion_text = "\n".join(matrix_lines)
    (ARTIFACTS / "confusion_matrices.tex").write_text(confusion_text, encoding="utf-8")
    (SUBMISSION / "tables" / "confusion_results.tex").write_text(confusion_text, encoding="utf-8")

    provenance = {"status": "complete_validation_only", "source_run": run_dir.name,
                  "source_manifest_sha256": sha256(run_dir / "manifest.json"),
                  "lstm_tuning_run": tuning_dir.name,
                  "lstm_tuning_manifest_sha256": sha256(tuning_dir / "manifest.json"),
                  "lstm_tuning_winner": tuning_manifest["winner"],
                  "split_sha256": manifest["split_sha256"], "validation_reviews": 2000,
                  "seeds": manifest["config"]["seeds"], "train_sizes": manifest["config"]["train_sizes"],
                  "test_scored": False,
                  "note": "All exported metrics and diagrams are validation-only; held-out test remains unopened."}
    (ARTIFACTS / "manifest.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


def appendix_table(seeds, sizes, lstm, transformer):
    lines = [
        "\\begin{table}[h]",
        "\\caption{All paired validation runs from the completed full grid. Gap is KLUE BERT minus LSTM macro-F1. Times include training and validation in seconds on the same RTX 5060 Ti.}",
        "\\label{tab:seed-results}",
        "\\centering\\scriptsize",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{rrrrrrrr}",
        "\\toprule",
        "Seed & Train $n$ & LSTM epoch & LSTM F1 & BERT epoch & BERT F1 & Gap & Time L/B \\\\",
        "\\midrule",
    ]
    for seed in seeds:
        for size in sizes:
            l = lstm[seed, size]
            t = transformer[seed, size]
            gap = float(t["val_macro_f1"]) - float(l["val_macro_f1"])
            row = (f"{seed} & {size:,} & {int(l['best_epoch'])} & {float(l['val_macro_f1']):.4f} & "
                   f"{int(t['best_epoch'])} & {float(t['val_macro_f1']):.4f} & {gap:+.4f} & "
                   f"{float(l['train_seconds']):.1f}/{float(t['train_seconds']):.1f}")
            lines.append(row + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    (SUBMISSION / "tables" / "seed_results.tex").write_text("\n".join(lines), encoding="utf-8")


def tuning_table(tuning_dir, baseline, original_lstm):
    manifest = json.loads((tuning_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete_validation_only" or manifest.get("test_scored") is not False:
        raise ValueError("A completed validation-only LSTM tuning run is required")
    summaries = read_csv(tuning_dir / "verification_summary.csv")
    lines = [
        r"\begin{table}[t]",
        r"\caption{Five-seed validation results for the three finalists from the 12-configuration LSTM screen. The original full-grid LSTM and deterministic baseline are included as references.}",
        r"\label{tab:lstm-tuning}",
        r"\centering\small",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"Configuration & Macro-F1 & Mean time (s) \\",
        r"\midrule",
        f"Original LSTM (32/64, 1 layer) & ${original_lstm['lstm_mean']:.4f} \\pm {original_lstm['lstm_sd']:.4f}$ & {original_lstm['lstm_time']:.1f} \\\\",
    ]
    labels = {
        "stacked128": "128/128, 2 layers, dropout 0.3",
        "emb64": "64/64, 1 layer",
        "bilstm128_lr_high": "128/128 bidirectional, LR 0.002",
    }
    for row in summaries:
        lines.append(f"{labels[row['name']]} & ${float(row['mean_val_macro_f1']):.4f} \\pm {float(row['sd_val_macro_f1']):.4f}$ & {float(row['mean_train_seconds']):.1f} \\\\")
    lines += [f"Naive Bayes & {baseline:.4f} & -- \\\\", r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (SUBMISSION / "tables" / "lstm_tuning_results.tex").write_text("\n".join(lines), encoding="utf-8")
    return manifest, summaries


def rgb(value):
    value = value.lstrip("#")
    return RGBColor.from_string(value)


def set_background(slide, color=PAPER):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(color)


def text_box(slide, x, y, w, h, text, size=22, color=INK, bold=False,
             align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, font="Arial"):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = shape.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.vertical_anchor = valign
    paragraph = frame.paragraphs[0]
    paragraph.alignment = align
    run = paragraph.add_run()
    run.text = text
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = rgb(color)
    return shape


def header(slide, title, number):
    text_box(slide, 0.67, 0.35, 11.2, 0.58, title, 28, NAVY, True)
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.67), Inches(1.08), Inches(12.0), Inches(0.03))
    line.fill.solid(); line.fill.fore_color.rgb = rgb(TEAL); line.line.fill.background()
    text_box(slide, 12.15, 6.87, 0.45, 0.23, f"{number:02d}", 11, SLATE, False, PP_ALIGN.RIGHT)


def box(slide, x, y, w, h, title, body="", fill=WHITE, edge=GRID,
        title_color=NAVY, body_color=SLATE, title_size=18, body_size=14):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid(); shape.fill.fore_color.rgb = rgb(fill)
    shape.line.color.rgb = rgb(edge)
    text_box(slide, x + 0.18, y + 0.12, w - 0.36, 0.35, title, title_size, title_color, True)
    if body:
        text_box(slide, x + 0.18, y + 0.55, w - 0.36, h - 0.67, body, body_size, body_color)
    return shape


def add_picture(slide, filename, x, y, w, h=None):
    return slide.shapes.add_picture(str(FIGURES / filename), Inches(x), Inches(y), width=Inches(w),
                                    height=Inches(h) if h else None)


def make_deck(summary, baseline, confusions, manifest, tuning_manifest, tuning_summaries):
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    slide = prs.slides.add_slide(blank); set_background(slide, NAVY)
    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.7), Inches(0.9), Inches(0.08), Inches(5.2))
    accent.fill.solid(); accent.fill.fore_color.rgb = rgb(TEAL); accent.line.fill.background()
    text_box(slide, 1.1, 1.2, 11.2, 1.7, "Korean movie-review\nsentiment analysis", 40, WHITE, True)
    text_box(slide, 1.1, 3.2, 11, 0.55, "Five-seed validation results · learning curves and LSTM tuning", 23, "#D7E9E6")
    text_box(slide, 1.1, 5.65, 11, 0.4, "Practical Machine Learning term project · 23 November 2026", 15, "#B9CFD0")

    slide = prs.slides.add_slide(blank); set_background(slide); header(slide, "Research question: can data erase a pretrained head start?", 2)
    box(slide, 0.8, 1.55, 3.7, 4.65, "Character LSTM", "Starts from scratch\n\nLearns characters, embeddings, and sentiment only from labeled movie reviews.", fill="#FFF7EA", edge=GOLD, title_color=GOLD, body_size=17)
    box(slide, 4.8, 1.55, 3.7, 4.65, "KLUE BERT", "Starts with Korean language knowledge\n\nFine-tunes a pretrained encoder and a new sentiment head.", fill=PALE_TEAL, edge=TEAL, title_color=TEAL, body_size=17)
    box(slide, 8.8, 1.55, 3.7, 4.65, "What we measure", "Does BERT's advantage shrink as labeled data grows from 500 to 8,000 reviews?\n\nQuality · variability · time", fill=WHITE, edge=NAVY, body_size=17)

    slide = prs.slides.add_slide(blank); set_background(slide); header(slide, "Fixed, balanced data—and a protected final test", 3)
    box(slide, 0.7, 1.55, 3.7, 2.0, "Train", "8,000 reviews\n4,000 negative · 4,000 positive", fill=PALE_TEAL, edge=TEAL, body_size=17)
    box(slide, 4.82, 1.55, 3.7, 2.0, "Validation", "2,000 reviews\nfixed for every configuration", fill=WHITE, edge=TEAL, body_size=17)
    box(slide, 8.94, 1.55, 3.7, 2.0, "Held-out test", "2,000 reviews\nnot scored yet", fill="#FFF7EA", edge=GOLD, title_color=GOLD, body_size=17)
    text_box(slide, 0.85, 4.2, 11.6, 1.45,
             "Empty text, conflicting labels, and exact duplicates are removed. Split hashes are frozen.\nRating-derived labels may still disagree with the wording of a review.",
             20, INK, False, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)

    slide = prs.slides.add_slide(blank); set_background(slide); header(slide, "Evidence flow: validation answers first, test answers last", 4)
    add_picture(slide, "experiment_pipeline.png", 0.75, 1.45, 11.85)
    text_box(slide, 0.9, 5.8, 11.5, 0.65, "This deck reports the completed validation grid. The one-time held-out test gate remains closed.", 19, GOLD, True, PP_ALIGN.CENTER)

    slide = prs.slides.add_slide(blank); set_background(slide); header(slide, "Three complete systems—not isolated algorithms", 5)
    box(slide, 0.6, 1.5, 3.8, 4.7, "Naive Bayes baseline", "Character bigrams + trigrams\n\nDeterministic\n8,000 training reviews\n\nSanity check for data and metrics", fill=WHITE, edge=NAVY, body_size=16)
    box(slide, 4.76, 1.5, 3.8, 4.7, "Character LSTM", "Train-only vocabulary\n32-d embedding · 64 hidden\n\nAdam · batch 32\n20-epoch budget\n\nBest validation epoch retained", fill="#FFF7EA", edge=GOLD, title_color=GOLD, body_size=16)
    box(slide, 8.92, 1.5, 3.8, 4.7, "KLUE BERT", "Pretrained Korean encoder\n192-token maximum\n\nAdamW · batch 16\n3-epoch budget · mixed precision\n\nBest validation epoch retained", fill=PALE_TEAL, edge=TEAL, title_color=TEAL, body_size=16)

    slide = prs.slides.add_slide(blank); set_background(slide); header(slide, "The completed experiment at a glance", 6)
    cards = [("5", "nested data sizes"), ("5", "random seeds"), ("50", "neural configurations"), ("2,000", "fixed validation reviews")]
    for i, (value, label) in enumerate(cards):
        x = 0.65 + i * 3.15
        box(slide, x, 1.55, 2.8, 1.75, value, label, fill=WHITE, edge=TEAL, title_color=TEAL, title_size=30, body_size=14)
    text_box(slide, 0.8, 4.0, 11.7, 0.5, "500 ⊂ 1,000 ⊂ 2,000 ⊂ 4,000 ⊂ 8,000 reviews", 27, NAVY, True, PP_ALIGN.CENTER)
    runtime = manifest["runtime"]
    text_box(slide, 0.8, 5.2, 11.7, 0.7,
             f"{runtime['accelerator']} · CUDA {runtime['cuda_runtime']} · mixed precision · {runtime['torch_threads']} CPU threads",
             18, SLATE, False, PP_ALIGN.CENTER)

    slide = prs.slides.add_slide(blank); set_background(slide); header(slide, "Learning curves: BERT leads at every labeled-data budget", 7)
    add_picture(slide, "learning_curve_full.png", 0.7, 1.32, 8.7)
    box(slide, 9.6, 1.7, 3.0, 1.45, "At 500 reviews", "BERT 0.826\nLSTM 0.623", fill=PALE_TEAL, edge=TEAL, body_size=18)
    box(slide, 9.6, 3.4, 3.0, 1.45, "At 8,000 reviews", "BERT 0.866\nLSTM 0.768", fill="#FFF7EA", edge=GOLD, body_size=18)
    text_box(slide, 9.65, 5.25, 2.9, 0.9, "Error bars show ±1 sample SD across five seeds.", 14, SLATE)

    slide = prs.slides.add_slide(blank); set_background(slide); header(slide, "The head start shrinks—but 8,000 labels do not erase it", 8)
    add_picture(slide, "paired_gap_full.png", 0.75, 1.35, 8.75)
    first, last = summary[0], summary[-1]
    box(slide, 9.65, 1.8, 2.8, 1.55, "Gap at 500", f"+{first['gap_mean']*100:.1f} points", fill=PALE_TEAL, edge=TEAL, title_color=TEAL, body_size=20)
    box(slide, 9.65, 3.65, 2.8, 1.55, "Gap at 8,000", f"+{last['gap_mean']*100:.1f} points", fill="#FFF7EA", edge=GOLD, title_color=GOLD, body_size=20)
    text_box(slide, 9.7, 5.55, 2.7, 0.65, "Evidence supports partial catch-up, not convergence.", 14, NAVY, True, PP_ALIGN.CENTER)

    slide = prs.slides.add_slide(blank); set_background(slide); header(slide, "Data-efficiency intuition: 500 pretrained examples beat 8,000 from scratch", 9)
    box(slide, 0.85, 1.65, 3.55, 3.65, "LSTM · 8,000", f"{last['lstm_mean']:.3f}", "#FFF7EA", GOLD, GOLD, INK, 20, 42)
    text_box(slide, 4.55, 2.65, 1.0, 0.7, "<", 46, SLATE, True, PP_ALIGN.CENTER)
    box(slide, 5.55, 1.65, 3.55, 3.65, "Naive Bayes · 8,000", f"{baseline:.3f}", WHITE, NAVY, NAVY, INK, 20, 42)
    text_box(slide, 9.2, 2.65, 1.0, 0.7, "<", 46, SLATE, True, PP_ALIGN.CENTER)
    box(slide, 10.05, 1.65, 2.45, 3.65, "BERT · 500", f"{first['bert_mean']:.3f}", PALE_TEAL, TEAL, TEAL, INK, 20, 42)
    text_box(slide, 0.9, 5.75, 11.5, 0.55, "Interpretation: the comparison includes BERT's pretraining advantage; it does not isolate architecture alone.", 17, SLATE, False, PP_ALIGN.CENTER)

    winner = tuning_manifest["winner"]
    slide = prs.slides.add_slide(blank); set_background(slide); header(slide, "Tuning improves the LSTM—but does not reverse the baseline result", 10)
    box(slide, 0.7, 1.55, 3.65, 3.75, "Original LSTM", f"32-d embedding · 64 hidden\n1 layer\n\n{last['lstm_mean']:.4f} ± {last['lstm_sd']:.4f}", fill="#FFF7EA", edge=GOLD, title_color=GOLD, body_size=18)
    box(slide, 4.85, 1.55, 3.65, 3.75, "Best tuned LSTM", f"128-d embedding · 128 hidden\n2 layers · dropout 0.3\n\n{winner['mean_val_macro_f1']:.4f} ± {winner['sd_val_macro_f1']:.4f}", fill=PALE_TEAL, edge=TEAL, title_color=TEAL, body_size=18)
    box(slide, 9.0, 1.55, 3.65, 3.75, "Naive Bayes", f"Character bigrams + trigrams\nDeterministic\n\n{baseline:.4f}", fill=WHITE, edge=NAVY, title_color=NAVY, body_size=18)
    text_box(slide, 0.9, 5.65, 11.5, 0.65, "12 configurations screened on seed 2028 · top 3 verified on five seeds · held-out test untouched", 17, SLATE, False, PP_ALIGN.CENTER)

    slide = prs.slides.add_slide(blank); set_background(slide); header(slide, "Quality versus per-configuration training time", 11)
    add_picture(slide, "speed_quality_full.png", 0.7, 1.35, 8.75)
    box(slide, 9.65, 1.8, 2.8, 1.65, "At 8,000", f"LSTM {last['lstm_time']:.1f}s\nBERT {last['bert_time']:.1f}s", fill=WHITE, edge=TEAL, body_size=18)
    box(slide, 9.65, 3.8, 2.8, 1.65, "Machine", "RTX 5060 Ti\nCUDA mixed precision", fill=PALE_TEAL, edge=TEAL, body_size=17)
    text_box(slide, 9.7, 5.8, 2.7, 0.45, "Times include validation each epoch.", 13, SLATE, False, PP_ALIGN.CENTER)

    slide = prs.slides.add_slide(blank); set_background(slide); header(slide, "At 8,000 reviews, BERT reduces both validation error types", 12)
    add_picture(slide, "validation_confusions_full.png", 0.85, 1.45, 8.7)
    box(slide, 9.75, 1.85, 2.6, 1.6, "LSTM", "~23% errors\nper true class", fill="#FFF7EA", edge=GOLD, title_color=GOLD, body_size=18)
    box(slide, 9.75, 3.75, 2.6, 1.6, "KLUE BERT", "11% negative\n16% positive", fill=PALE_TEAL, edge=TEAL, title_color=TEAL, body_size=18)
    text_box(slide, 9.75, 5.7, 2.6, 0.5, "Validation only · averaged over five seeds", 13, SLATE, False, PP_ALIGN.CENTER)

    slide = prs.slides.add_slide(blank); set_background(slide); header(slide, "What the completed validation evidence answers", 13)
    box(slide, 0.7, 1.55, 3.85, 4.6, "1 · Data helps both", "LSTM gains 14.6 points; BERT gains 4.0 points from 500 to 8,000 reviews.", fill=WHITE, edge=NAVY, body_size=18)
    box(slide, 4.75, 1.55, 3.85, 4.6, "2 · BERT stays ahead", "The paired advantage narrows from 20.3 to 9.7 macro-F1 points but remains positive for every seed and size.", fill=PALE_TEAL, edge=TEAL, body_size=18)
    box(slide, 8.8, 1.55, 3.85, 4.6, "3 · Tuning helps modestly", "The best tuned LSTM gains 1.06 points and lowers SD to 0.0030, but remains 3.90 points below Naive Bayes.", fill="#FFF7EA", edge=GOLD, body_size=18)

    slide = prs.slides.add_slide(blank); set_background(slide); header(slide, "What remains behind the one-time test gate", 14)
    box(slide, 0.8, 1.55, 3.7, 4.6, "Held-out quality", "Accuracy and macro-F1 on the same 2,000 unseen reviews\n\nFinal confusion counts and inference time", fill=WHITE, edge=NAVY, body_size=17)
    box(slide, 4.82, 1.55, 3.7, 4.6, "Language subgroups", "Negation and contrast cue counts\n\nDescriptive subgroup macro-F1", fill=WHITE, edge=TEAL, body_size=17)
    box(slide, 8.84, 1.55, 3.7, 4.6, "Human review", "Read 40 sampled errors\n\nDistinguish model errors, ambiguity, and possible rating-label mismatch", fill="#FFF7EA", edge=GOLD, title_color=GOLD, body_size=17)

    slide = prs.slides.add_slide(blank); set_background(slide, NAVY)
    text_box(slide, 0.9, 0.9, 11.5, 0.7, "Conclusion", 34, WHITE, True)
    text_box(slide, 0.95, 2.0, 11.3, 1.35, "Pretraining behaves like a strong head start:\nmore labeled data narrows the gap, but does not close it.", 31, "#D7E9E6", True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
    text_box(slide, 1.2, 4.2, 10.9, 1.0, "At 8,000 reviews: KLUE BERT 0.8657 · tuned LSTM 0.7790 · Naive Bayes 0.8180", 21, WHITE, False, PP_ALIGN.CENTER)
    text_box(slide, 1.2, 5.55, 10.9, 0.5, "Next scientific step: freeze this run, then open the held-out test exactly once.", 17, "#B9CFD0", False, PP_ALIGN.CENTER)

    output = SUBMISSION / "full_pipeline_presentation_2026-11-23.pptx"
    prs.save(output)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--tuning-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps", "auto"), default="auto")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    tuning_dir = args.tuning_dir.resolve()
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete_validation_only" or manifest["mode"] != "full":
        raise ValueError("A completed full validation run is required")
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        device = args.device
    lstm_rows = read_csv(run_dir / "lstm_learning_curve_runs.csv")
    transformer_rows = read_csv(run_dir / "transformer_runs.csv")
    seeds, sizes, summary, lstm, transformer = summarize(lstm_rows, transformer_rows)
    baseline = json.loads((run_dir / "baseline.json").read_text(encoding="utf-8"))["val_macro_f1"]
    learning_curve(summary, baseline)
    gap_curve(summary)
    speed_quality(summary, baseline)
    pipeline_figure()
    confusions = validation_confusions(run_dir, manifest, device)
    confusion_figure(confusions)
    appendix_table(seeds, sizes, lstm, transformer)
    tuning_manifest, tuning_summaries = tuning_table(tuning_dir, baseline, summary[-1])
    export_legacy_artifacts(run_dir, manifest, summary, baseline, lstm_rows,
                            transformer_rows, confusions, tuning_dir, tuning_manifest)
    output = make_deck(summary, baseline, confusions, manifest, tuning_manifest, tuning_summaries)
    print(f"Generated figures in {FIGURES}")
    print(f"Generated presentation: {output}")


if __name__ == "__main__":
    main()
