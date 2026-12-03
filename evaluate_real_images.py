#!/usr/bin/env python
"""
evaluate_real_images.py  -  Member 2: reproducible evaluation on REAL handwritten images.

What it does (in order):
  1. Reads results/real_test_data.csv (the ground truth YOU verified) and the images in real_images/.
  2. Loads Member 1's checkpoint and runs the existing pipeline (pipeline.py) on every image.
  3. Computes: exact-number accuracy, digit-count (segmentation) rate, digit accuracy, CER, confusion matrix.
  4. Compares pipeline settings on the SAME images (before/after) so no change is claimed without evidence.
  5. Saves: report (markdown), detailed predictions CSV, manual-review list, plots, annotated images.
  6. Optionally writes predicted_number (and digit_count) back into real_test_data.csv (--update-csv).

It NEVER invents ground truth: rows whose ground_truth is blank are not scored and are listed for manual review.

Run from the project folder (the one that contains pipeline.py):
    python evaluate_real_images.py --checkpoint cnn_best.pt
"""
import argparse
import csv
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

DIGITS_AR = "٠١٢٣٤٥٦٧٨٩"
DIGIT_MAP = str.maketrans(DIGITS_AR + "۰۱۲۳۴۵۶۷۸۹", "0123456789" * 2)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
LOW_CONF = 0.90

# Pipeline settings that are compared on the SAME images.
# "Member 1 original" reproduces the behaviour of the first pipeline.py (no splitting, no artifact filter, merge 0.012).
CONFIGS = {
    "A: original (merge 0.012, no splitting, no artifact filter)": dict(merge_ratio=0.012, split_wide=False, clean_artifacts=False),
    "B: + splitting + artifact filter (merge 0.012)":              dict(merge_ratio=0.012),
    "C: + splitting + artifact filter (merge 0.008)":              dict(merge_ratio=0.008),
    "D: merge 0.008, no artifact filter":                          dict(merge_ratio=0.008, clean_artifacts=False),
}


# ----------------------------------------------------------------------------- helpers
def to_western(text):
    return str(text).strip().translate(DIGIT_MAP)


def align(gt, pred):
    """Levenshtein distance + the list of operations (match / sub / del / ins)."""
    n, m = len(gt), len(pred)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        D[i][0] = i
    for j in range(m + 1):
        D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i-1][j] + 1, D[i][j-1] + 1, D[i-1][j-1] + (gt[i-1] != pred[j-1]))
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i][j] == D[i-1][j-1] + (gt[i-1] != pred[j-1]):
            ops.append(("match" if gt[i-1] == pred[j-1] else "sub", gt[i-1], pred[j-1])); i -= 1; j -= 1
        elif i > 0 and D[i][j] == D[i-1][j] + 1:
            ops.append(("del", gt[i-1], None)); i -= 1
        else:
            ops.append(("ins", None, pred[j-1])); j -= 1
    return D[n][m], ops[::-1]


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def pct(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.1f}%"


def resolve_checkpoint(path, extract_dir):
    path = Path(path)
    if path.suffix.lower() != ".zip":
        return path
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if any(n.endswith("data.pkl") for n in names):
            return path
        cands = [n for n in names if n.lower().endswith((".pt", ".pth"))]
        if len(cands) != 1:
            raise ValueError(f"Expected one .pt/.pth inside {path.name}, found: {names}")
        extract_dir.mkdir(parents=True, exist_ok=True)
        z.extract(cands[0], extract_dir)
        return extract_dir / cands[0]


def build_predict_fn(checkpoint, project_dir):
    import os
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    import torch
    from pipeline import load_cnn, make_torch_predict_fn
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = resolve_checkpoint(checkpoint, Path(project_dir) / "model_extracted")
    model = load_cnn(ckpt, device)
    print(f"Loaded checkpoint: {ckpt}  (device: {device})")
    return make_torch_predict_fn(model, device)


# ----------------------------------------------------------------------------- core evaluation
def read_rows(csv_path):
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        return list(reader), reader.fieldnames


def run_pipeline(rows, images_dir, predict_fn, seg_kwargs, debug_dir=None):
    """Run the existing pipeline on every row. Returns one result dict per row (never raises)."""
    from pipeline import read_number
    out = []
    for r in rows:
        name = (r.get("image_name") or "").strip()
        path = Path(images_dir) / name
        res = dict(image_name=name, pred="", conf_min=None, n_detected=0, status="", error="")
        if not name or not path.exists():
            res.update(status="Image file not found", error=str(path))
        else:
            try:
                dbg = (Path(debug_dir) / f"{path.stem}_debug.jpg") if debug_dir else None
                o = read_number(path, predict_fn, debug_path=dbg, **seg_kwargs)
                res.update(pred=to_western(o["number"]), conf_min=o.get("min_confidence"),
                           n_detected=len(o["digits"]),
                           status="OK" if o["number"] else "No digits detected")
            except Exception as e:                         # keep going, record the failure
                res.update(status="Error", error=f"{type(e).__name__}: {e}")
        out.append(res)
    return out


def score(rows, results):
    """Metrics over the rows that have a non-blank ground truth."""
    per_image, conf = [], np.zeros((11, 11), int)
    missing_files = 0
    tot_edit = tot_len = digit_match = 0
    for r, res in zip(rows, results):
        gt = to_western(r.get("ground_truth") or "")
        if not gt:
            continue
        if res["status"] == "Image file not found":      # a file problem, not a pipeline result: do not score
            missing_files += 1
            continue
        pred = res["pred"]
        dist, ops = align(gt, pred)
        for op, g, p in ops:
            if op in ("match", "sub"):
                conf[int(g), int(p)] += 1
            elif op == "del":
                conf[int(g), 10] += 1
            else:
                conf[10, int(p)] += 1
        digit_match += sum(1 for op, _, _ in ops if op == "match")
        tot_edit += dist
        tot_len += len(gt)
        if res["status"] not in ("OK",):
            category = res["status"]
        elif pred == gt:
            category = "Correct"
        elif len(pred) > len(gt):
            category = "Too many digits (false segment or split digit)"
        elif len(pred) < len(gt):
            category = "Too few digits (merged or missed digits)"
        else:
            category = "Right count, wrong digit(s) (recognition error)"
        per_image.append(dict(image_name=res["image_name"], ground_truth=gt, predicted=pred, edit_distance=dist,
                              cer=dist / len(gt), correct=pred == gt, count_ok=len(pred) == len(gt),
                              category=category, n_gt=len(gt), n_pred=len(pred), conf_min=res["conf_min"]))
    n = len(per_image)
    exact = sum(p["correct"] for p in per_image)
    count_ok = sum(p["count_ok"] for p in per_image)
    return dict(n=n, exact=exact, count_ok=count_ok, missing_files=missing_files,
                exact_acc=exact / n if n else float("nan"), count_rate=count_ok / n if n else float("nan"),
                digit_acc=digit_match / tot_len if tot_len else float("nan"),
                cer_micro=tot_edit / tot_len if tot_len else float("nan"),
                cer_mean=float(np.mean([p["cer"] for p in per_image])) if per_image else float("nan"),
                per_image=per_image, confusion=conf, total_digits=tot_len, digit_match=digit_match)


# ----------------------------------------------------------------------------- outputs
def save_plots(metrics, plots_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plots_dir.mkdir(parents=True, exist_ok=True)
    conf = metrics["confusion"]
    labels_r = [str(i) for i in range(10)] + ["extra"]
    labels_c = [str(i) for i in range(10)] + ["missed"]
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.imshow(conf, cmap="Blues")
    ax.set_xticks(range(11)); ax.set_xticklabels(labels_c); ax.set_yticks(range(11)); ax.set_yticklabels(labels_r)
    ax.set_xlabel("Predicted digit"); ax.set_ylabel("True digit")
    ax.set_title("Digit confusion matrix (real images)\n'missed' = true digit not detected, 'extra' = false digit detected")
    for i in range(11):
        for j in range(11):
            if conf[i, j]:
                ax.text(j, i, conf[i, j], ha="center", va="center",
                        color="white" if conf[i, j] > conf.max() / 2 else "black", fontsize=9)
    fig.tight_layout(); fig.savefig(plots_dir / "confusion_matrix.png", dpi=150); plt.close(fig)

    by_len = defaultdict(lambda: [0, 0])
    for p in metrics["per_image"]:
        by_len[p["n_gt"]][1] += 1
        by_len[p["n_gt"]][0] += p["correct"]
    if by_len:
        ks = sorted(by_len)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar([str(k) for k in ks], [by_len[k][0] / by_len[k][1] * 100 for k in ks], color="#4C78A8")
        for i, k in enumerate(ks):
            ax.text(i, by_len[k][0] / by_len[k][1] * 100 + 1, f"{by_len[k][0]}/{by_len[k][1]}", ha="center", fontsize=9)
        ax.set_ylim(0, 112); ax.set_xlabel("Number of digits in the image"); ax.set_ylabel("Exact-number accuracy (%)")
        ax.set_title("Exact accuracy by digit count (real images)")
        fig.tight_layout(); fig.savefig(plots_dir / "accuracy_by_digit_count.png", dpi=150); plt.close(fig)

    cats = Counter(p["category"] for p in metrics["per_image"])
    fig, ax = plt.subplots(figsize=(8, 3.5))
    names = list(cats)
    ax.barh(names, [cats[c] for c in names], color="#F58518")
    ax.set_xlabel("Number of images"); ax.set_title("Outcome per image (real images)")
    fig.tight_layout(); fig.savefig(plots_dir / "outcome_categories.png", dpi=150); plt.close(fig)


def group_table(rows, metrics, column):
    values = {r["image_name"]: (r.get(column) or "").strip() for r in rows}
    g = defaultdict(lambda: [0, 0])
    for p in metrics["per_image"]:
        v = values.get(p["image_name"], "")
        if v:
            g[v][1] += 1
            g[v][0] += p["correct"]
    return {k: tuple(v) for k, v in sorted(g.items())}


def write_report(path, rows, main_name, main, compare, review, args):
    lo, hi = wilson(main["exact"], main["n"])
    L = []
    A = L.append
    A("# Real-image evaluation report (Member 2 pipeline)\n")
    A("> This report covers **only the real handwritten images** listed in `real_test_data.csv`. "
      "It is separate from the dataset (MADBase-style) integration test and from synthetic tests. Do not mix the numbers.\n")
    A(f"- Images in CSV: **{len(rows)}**")
    A(f"- Images with a verified ground truth (scored): **{main['n']}**")
    blank = sum(1 for r in rows if not (r.get("ground_truth") or "").strip())
    A(f"- Images without ground truth (NOT scored, need manual review): **{blank}**")
    A(f"- Images listed in the CSV but missing from the images folder (NOT scored): **{main['missing_files']}**")
    A(f"- Main pipeline setting: **{main_name}**\n")
    A("## 1. Main results\n")
    A("| Metric | Result | What it means |\n|---|---|---|")
    A(f"| Exact full-number accuracy | **{main['exact']}/{main['n']} = {pct(main['exact_acc'])}** (95% CI {pct(lo)} to {pct(hi)}) | The whole number was read exactly right |")
    A(f"| Digit-count (segmentation) rate | **{main['count_ok']}/{main['n']} = {pct(main['count_rate'])}** | The pipeline found the right number of digits |")
    A(f"| Digit-level accuracy | **{main['digit_match']}/{main['total_digits']} = {pct(main['digit_acc'])}** | Share of true digits that were read correctly (aligned) |")
    A(f"| CER (total errors / total true digits) | **{pct(main['cer_micro'])}** | Lower is better. 0% = perfect |")
    A(f"| CER (average per image) | **{pct(main['cer_mean'])}** | Same, averaged over images |\n")
    A("The 95% interval is wide when there are few images: it shows how uncertain the percentage is.\n")

    A("## 2. What went wrong (per image outcome)\n")
    A("| Outcome | Images |\n|---|---|")
    for c, k in Counter(p["category"] for p in main["per_image"]).most_common():
        A(f"| {c} | {k} |")
    A("")
    bad = [p for p in main["per_image"] if not p["correct"]]
    if bad:
        A("| Image | True | Predicted | Outcome |\n|---|---|---|---|")
        for p in bad:
            A(f"| {p['image_name']} | {p['ground_truth']} | {p['predicted'] or '(nothing)'} | {p['category']} |")
        A("")

    A("## 3. Accuracy by digit count and by recorded conditions\n")
    by_len = defaultdict(lambda: [0, 0])
    for p in main["per_image"]:
        by_len[p["n_gt"]][1] += 1
        by_len[p["n_gt"]][0] += p["correct"]
    A("| Digits in image | Correct / total |\n|---|---|")
    for k in sorted(by_len):
        A(f"| {k} | {by_len[k][0]}/{by_len[k][1]} |")
    A("")
    for col in ("writer", "pen_type", "paper_type", "lighting", "digit_spacing"):
        t = group_table(rows, main, col)
        if t:
            A(f"**By `{col}`** (only rows where this column was filled in)\n")
            A("| Value | Correct / total |\n|---|---|")
            for k, (c, n) in t.items():
                A(f"| {k} | {c}/{n} |")
            A("")
        else:
            A(f"*`{col}` is empty in the CSV, so no breakdown is possible (it must be filled in manually).*\n")

    A("## 4. Before / after comparison on the SAME images\n")
    A("| Setting | Exact accuracy | Digit-count rate | Digit accuracy | CER |\n|---|---|---|---|---|")
    for name, m in compare.items():
        A(f"| {name} | {m['exact']}/{m['n']} ({pct(m['exact_acc'])}) | {pct(m['count_rate'])} | {pct(m['digit_acc'])} | {pct(m['cer_micro'])} |")
    A("\nA setting is only better if the numbers above are better on these images. With few images, small "
      "differences (one image) can be luck, so prefer a change only when the gain is clear.\n")

    A("## 5. Images that need manual review\n")
    if review:
        A("| Image | Reason |\n|---|---|")
        for name, why in review:
            A(f"| {name} | {why} |")
    else:
        A("None.")
    A("\n## 6. Files produced\n")
    A("- `results/real_predictions_detailed.csv`: every image, ground truth, prediction, outcome")
    A("- `results/manual_review_list.csv`: images that need a human check")
    A("- `results/plots/confusion_matrix.png`, `accuracy_by_digit_count.png`, `outcome_categories.png`")
    A("- `results/real_eval_debug_images/`: annotated image per file (green box = confident digit, orange = low confidence)")
    path.write_text("\n".join(L), encoding="utf-8")


def evaluate(project_dir, predict_fn, csv_path=None, images_dir=None, merge_ratio=0.008,
             compare=True, update_csv=False, results_dir=None):
    project_dir = Path(project_dir)
    csv_path = Path(csv_path) if csv_path else project_dir / "results" / "real_test_data.csv"
    images_dir = Path(images_dir) if images_dir else project_dir / "real_images"
    results_dir = Path(results_dir) if results_dir else project_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    debug_dir = results_dir / "real_eval_debug_images"
    debug_dir.mkdir(parents=True, exist_ok=True)

    rows, fields = read_rows(csv_path)
    main_cfg = dict(merge_ratio=merge_ratio)
    main_name = f"merge_ratio={merge_ratio} with splitting + artifact filter (pipeline defaults)"

    results = run_pipeline(rows, images_dir, predict_fn, main_cfg, debug_dir)
    main = score(rows, results)

    comp = {}
    if compare:
        for name, cfg in CONFIGS.items():
            res = run_pipeline(rows, images_dir, predict_fn, cfg)
            comp[name] = score(rows, res)

    # review list
    review = []
    for r, res in zip(rows, results):
        why = []
        if not (r.get("ground_truth") or "").strip():
            why.append("ground_truth is blank (fill in by looking at the image)")
        if res["status"] != "OK":
            why.append(f"pipeline status: {res['status']} {res['error']}".strip())
        else:
            gt = to_western(r.get("ground_truth") or "")
            if gt and res["pred"] != gt:
                why.append(f"prediction {res['pred']} differs from ground truth {gt}: check the label AND the image")
            if res["conf_min"] is not None and res["conf_min"] < LOW_CONF:
                why.append(f"low model confidence ({res['conf_min']:.2f})")
        if why:
            review.append((res["image_name"], "; ".join(why)))

    # detailed predictions CSV
    with open(results_dir / "real_predictions_detailed.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["image_name", "ground_truth", "predicted_number", "status", "digits_detected", "min_confidence", "correct"])
        for r, res in zip(rows, results):
            gt = to_western(r.get("ground_truth") or "")
            w.writerow([res["image_name"], gt, res["pred"], res["status"], res["n_detected"],
                        "" if res["conf_min"] is None else round(res["conf_min"], 4),
                        "" if not gt else str(res["pred"] == gt)])
    with open(results_dir / "manual_review_list.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["image_name", "reason"]); w.writerows(review)

    save_plots(main, results_dir / "plots")
    write_report(results_dir / "real_evaluation_report.md", rows, main_name, main, comp, review, None)

    if update_csv:
        backup = csv_path.with_name(csv_path.stem + ".backup.csv")
        if not backup.exists():
            shutil.copyfile(csv_path, backup)                      # never overwrite an existing backup
        for r, res in zip(rows, results):
            r["predicted_number"] = res["pred"]
            gt = to_western(r.get("ground_truth") or "")
            if gt and not (r.get("digit_count") or "").strip():
                r["digit_count"] = str(len(gt))                    # derived from the verified ground truth only
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader(); w.writerows(rows)
    return main, comp, review


def print_summary(main, comp, review):
    print("\n=== REAL-IMAGE RESULTS (separate from the dataset test) ===")
    print(f"Scored images            : {main['n']}")
    print(f"Exact number accuracy    : {main['exact']}/{main['n']} = {pct(main['exact_acc'])}")
    print(f"Digit-count rate         : {main['count_ok']}/{main['n']} = {pct(main['count_rate'])}")
    print(f"Digit-level accuracy     : {main['digit_match']}/{main['total_digits']} = {pct(main['digit_acc'])}")
    print(f"CER (total)              : {pct(main['cer_micro'])}")
    if comp:
        print("\nBefore/after on the same images:")
        for name, m in comp.items():
            print(f"  {name}\n      exact {m['exact']}/{m['n']}  count-rate {pct(m['count_rate'])}  CER {pct(m['cer_micro'])}")
    print(f"\nImages needing manual review: {len(review)} (see results/manual_review_list.csv)")


def main():
    ap = argparse.ArgumentParser(description="Evaluate the pipeline on real handwritten images.")
    ap.add_argument("--project-dir", default=".", help="folder that contains pipeline.py (default: current folder)")
    ap.add_argument("--checkpoint", default="cnn_best.pt", help="Member 1's checkpoint (relative to project dir or absolute)")
    ap.add_argument("--csv", default=None, help="default: results/real_test_data.csv")
    ap.add_argument("--images", default=None, help="default: real_images")
    ap.add_argument("--merge-ratio", type=float, default=0.008)
    ap.add_argument("--no-compare", action="store_true", help="skip the before/after comparison")
    ap.add_argument("--update-csv", action="store_true", help="write predicted_number (and digit_count) into the CSV (a backup is kept)")
    a = ap.parse_args()

    project = Path(a.project_dir).resolve()
    sys.path.insert(0, str(project))
    ckpt = Path(a.checkpoint)
    ckpt = ckpt if ckpt.is_absolute() else project / ckpt
    if not ckpt.exists():
        sys.exit(f"Checkpoint not found: {ckpt}")
    predict_fn = build_predict_fn(ckpt, project)
    main_m, comp, review = evaluate(project, predict_fn, a.csv, a.images, a.merge_ratio,
                                    compare=not a.no_compare, update_csv=a.update_csv)
    print_summary(main_m, comp, review)
    print("\nReport: results/real_evaluation_report.md")


if __name__ == "__main__":
    main()
