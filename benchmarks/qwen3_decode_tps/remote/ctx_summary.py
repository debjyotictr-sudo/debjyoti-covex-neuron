"""Medians per context limit for ctx_test.sh, written to <run>/summary.csv.

  python ctx_summary.py <run_dir> <runs>

Limits with all their runs complete are included; the change column is against 16384.
A run with a failed request or wrong output lengths is reported as INVALID and exits 1.
"""

import csv
import glob
import json
import os
import statistics
import sys

from results_metrics import METRICS, run_metrics

run, runs = sys.argv[1], int(sys.argv[2])
tokens = [json.loads(line)["output_tokens"] for line in open(os.path.join(run, "prompts.jsonl"), encoding="utf-8")]
rows, bad = [], []
for d in sorted(glob.glob(os.path.join(run, "ctx*")), key=lambda p: -int(os.path.basename(p)[3:])):
    data = []
    for r in range(1, runs + 1):
        path = os.path.join(d, f"bench_c8_r{r}.json")
        if not os.path.exists(path):
            continue
        m, reason = run_metrics(path, len(tokens), tokens)
        if m is None:
            bad.append(f"{os.path.basename(d)} run {r}: {reason}")
        else:
            data.append(m)
    if len(data) == runs:
        med = {k: statistics.median(m[k] for m in data) for k in METRICS}
        rows.append({"max_model_len": int(os.path.basename(d)[3:]), **{k: round(med[k], 5) for k in METRICS},
                     "tps_min": round(min(m["tps"] for m in data), 1), "tps_max": round(max(m["tps"] for m in data), 1)})
for b in bad:
    print("INVALID:", b)
if not rows:
    sys.exit(1)
ref = next((r for r in rows if r["max_model_len"] == 16384), None)
for r in rows:
    r["tps_change_vs_16384_pct"] = round(100 * (r["tps"] / ref["tps"] - 1), 2) if ref else ""
with open(os.path.join(run, "summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(open(os.path.join(run, "summary.csv")).read())
sys.exit(1 if bad else 0)
