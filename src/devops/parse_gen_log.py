"""Parse ShapeQ two-stage generator loss_history TSV files.

The two-stage generator (generate_synthetic_images_twostage.py wrapping
generate_synthetic_images_coarse2fine.CoarseToFineGenerator) writes one TSV per
batch under <output_dir>/loss_history_batch{idx:04d}.txt with columns:

    stage  resolution  iteration  total  onehot  bn  tv  cam  shape  edge  grad

This script aggregates them into:
    --output_csv      full per-iter table (with batch column prepended)
    --output_summary  per-stage plateau summary across all batches

Plateau summary uses the LAST `--tail_iters` iterations of each stage in each
batch. Those iterations reflect the post-LR-decay steady state, which is what
the saved synthetic image actually represents.
"""
import argparse
import csv
import os
import re
from glob import glob
from statistics import mean

LOSS_KEYS = ["total", "onehot", "bn", "tv", "cam", "shape", "edge", "grad"]
META_KEYS = ["batch", "stage", "resolution", "iteration"]
HEADER_KEYS = META_KEYS + LOSS_KEYS

BATCH_RE = re.compile(r"loss_history_batch(\d+)\.txt$")


def parse_tsv(path):
    rows = []
    with open(path, "r", errors="replace") as fp:
        for line in fp:
            line = line.rstrip("\n")
            if not line or line.startswith("stage"):
                continue
            cols = line.split("\t")
            if len(cols) < 11:
                continue
            try:
                rows.append({
                    "stage": int(cols[0]),
                    "resolution": int(cols[1]),
                    "iteration": int(cols[2]),
                    "total": float(cols[3]),
                    "onehot": float(cols[4]),
                    "bn": float(cols[5]),
                    "tv": float(cols[6]),
                    "cam": float(cols[7]),
                    "shape": float(cols[8]),
                    "edge": float(cols[9]),
                    "grad": float(cols[10]),
                })
            except ValueError:
                continue
    return rows


def summarize(all_rows, tail_iters):
    """Per-stage plateau summary across all batches.

    For each (batch, stage), take the last `tail_iters` iterations as plateau.
    Then average plateau values across all batches per stage.
    """
    if not all_rows:
        return []

    by_bs = {}
    for r in all_rows:
        by_bs.setdefault((r["batch"], r["stage"]), []).append(r)

    plateau_per_bs = []
    for (batch, stage), rows in by_bs.items():
        rows.sort(key=lambda r: r["iteration"])
        tail = rows[-tail_iters:] if len(rows) > tail_iters else rows
        rec = {"batch": batch, "stage": stage, "n_iter": len(rows), "tail_n": len(tail),
               "resolution": rows[-1]["resolution"]}
        for k in LOSS_KEYS:
            rec[k] = mean(r[k] for r in tail)
        plateau_per_bs.append(rec)

    by_stage = {}
    for r in plateau_per_bs:
        by_stage.setdefault(r["stage"], []).append(r)

    summary_rows = []
    for stage in sorted(by_stage):
        recs = by_stage[stage]
        agg = {
            "stage": stage,
            "resolution": recs[0]["resolution"],
            "n_batches": len(recs),
            "n_iter_per_batch": int(mean(r["n_iter"] for r in recs)),
            "tail_iters": recs[0]["tail_n"],
        }
        for k in LOSS_KEYS:
            agg[f"tail_{k}"] = mean(r[k] for r in recs)
        summary_rows.append(agg)
    return summary_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log_dir", required=True,
                    help="Directory containing loss_history_batch*.txt")
    ap.add_argument("--output_csv", required=True)
    ap.add_argument("--output_summary", required=True)
    ap.add_argument("--tail_iters", type=int, default=200,
                    help="Last N iters per (batch, stage) used for plateau average")
    args = ap.parse_args()

    log_paths = sorted(glob(os.path.join(args.log_dir, "loss_history_batch*.txt")))
    if not log_paths:
        raise SystemExit(f"No loss_history_batch*.txt under {args.log_dir}")

    all_rows = []
    for path in log_paths:
        m = BATCH_RE.search(path)
        batch = int(m.group(1)) if m else -1
        for r in parse_tsv(path):
            all_rows.append({"batch": batch, **r})

    summary_rows = summarize(all_rows, args.tail_iters)

    with open(args.output_csv, "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=HEADER_KEYS)
        w.writeheader()
        w.writerows(all_rows)

    summary_fields = ["stage", "resolution", "n_batches", "n_iter_per_batch",
                      "tail_iters"] + [f"tail_{k}" for k in LOSS_KEYS]
    with open(args.output_summary, "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=summary_fields)
        w.writeheader()
        w.writerows(summary_rows)

    print()
    print(f"[parse] loss_history files: {len(log_paths)}  per-iter rows: {len(all_rows)}")
    print(f"[parse] summary -> {args.output_summary}")
    cols = ["stage", "res", "tot", "onehot", "bn", "tv", "cam", "shape", "edge", "grad"]
    print(f"{cols[0]:>5} {cols[1]:>5} "
          + " ".join(f"{c:>10}" for c in cols[2:]))
    for r in summary_rows:
        print(f"{r['stage']:>5d} {r['resolution']:>5d} "
              f"{r['tail_total']:10.4f} {r['tail_onehot']:10.4f} "
              f"{r['tail_bn']:10.4f} {r['tail_tv']:10.4f} "
              f"{r['tail_cam']:10.4f} {r['tail_shape']:10.4f} "
              f"{r['tail_edge']:10.4f} {r['tail_grad']:10.6f}")


if __name__ == "__main__":
    main()
