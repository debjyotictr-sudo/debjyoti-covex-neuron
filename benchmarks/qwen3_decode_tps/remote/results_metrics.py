"""Turn `vllm bench serve --save-detailed` results into the report metrics, plus
plan's TPOT p50/p99; and compare greedy outputs. Standard library only.

  python results_metrics.py greedy <reference.jsonl> <variant.jsonl>      # exit 1 below 95% identical
  python results_metrics.py summary <run_dir> "<variants>" "<levels>" <runs> <rollouts.jsonl>

Per run: TTFT p50/p95, ITL mean, TPOT p50/p99, TPS (output tokens/s) and requests/s are vLLM's own
numbers. E2E per request is its time to first token plus its inter-token gaps (both saved in
seconds); p50 and p95 use linear interpolation, as vLLM's percentiles do.
Each reported value is the median of the runs. A run with a failed or missing request, or output
lengths other than the workload's, makes the summary fail.
"""

import csv
import json
import math
import os
import statistics
import sys

VLLM_KEYS = {"ttft_p50_s": ("median_ttft_ms", 1e-3), "ttft_p95_s": ("p95_ttft_ms", 1e-3),
             "itl_mean_s": ("mean_itl_ms", 1e-3), "tpot_p50_s": ("median_tpot_ms", 1e-3),
             "tpot_p99_s": ("p99_tpot_ms", 1e-3), "tps": ("output_throughput", 1),
             "requests_per_s": ("request_throughput", 1)}
METRICS = ["ttft_p50_s", "ttft_p95_s", "itl_mean_s", "tps", "e2e_p50_s", "e2e_p95_s", "requests_per_s",
           "tpot_p50_s", "tpot_p99_s"]


def percentile(values, p):
    ordered = sorted(values)
    position = (len(ordered) - 1) * p / 100
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def run_metrics(path, expected_requests, expected_tokens):
    """Return (metrics, None) or (None, reason)."""
    if not os.path.exists(path):
        return None, "no result file"
    d = json.load(open(path))
    if d.get("completed") != expected_requests or d.get("failed", 0) != 0:
        return None, f"completed {d.get('completed')}/{expected_requests}, failed {d.get('failed')}"
    lens = d.get("output_lens") or []
    if sorted(lens) != sorted(expected_tokens):
        return None, f"output lengths differ from the workload (total {sum(lens)}, expected {sum(expected_tokens)})"
    missing = [k for k, _ in VLLM_KEYS.values() if k not in d] + [k for k in ("ttfts", "itls") if k not in d]
    if missing:
        return None, "missing fields " + ", ".join(missing)
    out = {name: d[key] * scale for name, (key, scale) in VLLM_KEYS.items()}
    e2e = [t + sum(g) for t, g in zip(d["ttfts"], d["itls"])]
    if len(e2e) != expected_requests:
        return None, "per-request timings are incomplete"
    out["e2e_p50_s"], out["e2e_p95_s"] = percentile(e2e, 50), percentile(e2e, 95)
    return out, None


def greedy(base, variant, min_fraction=0.95):
    min_fraction = float(min_fraction)
    a ={r["i"]: r["text"] for r in map(json.loads, open(base, encoding="utf-8"))}
    b = {r["i"]: r["text"] for r in map(json.loads, open(variant, encoding="utf-8"))}
    if not a or a.keys() != b.keys():
        print(f"INVALID: different output sets ({len(a)} vs {len(b)})")
        return 1
    diverged = {i: next((n for n, (x, y) in enumerate(zip(a[i], b[i])) if x != y), min(len(a[i]), len(b[i])))
                for i in a if a[i] != b[i]}
    same = len(a) - len(diverged)
    ok = same >= min_fraction * len(a)
    print(f"{same}/{len(a)} outputs identical; threshold {min_fraction:.0%}: {'PASS' if ok else 'FAIL'}")
    for i, n in sorted(diverged.items()):
        print(f"  prompt {i}: first difference at character {n}")
    return 0 if ok else 1


def summary(run, variants, levels, runs, workload):
    tokens = [json.loads(line)["output_tokens"] for line in open(workload, encoding="utf-8")]
    variants, levels, runs = variants.split(), [int(c) for c in levels.split()], int(runs)
    results, bad = {}, []
    for v in variants:
        results[v] = {}
        for c in levels:
            data = []
            for r in range(1, runs + 1):
                m, reason = run_metrics(os.path.join(run, v, f"bench_c{c}_r{r}.json"), len(tokens), tokens)
                if m is None:
                    bad.append(f"{v} concurrency {c} run {r}: {reason}")
                else:
                    data.append(m)
            if len(data) == runs:                                       # no medians from partial sets
                results[v][str(c)] = {k: statistics.median(m[k] for m in data) for k in METRICS}
                results[v][str(c)]["tps_runs"] = [m["tps"] for m in data]
    for b in bad:
        print("INVALID:", b)
    if bad or not variants:
        return 1
    reference = variants[0]
    rows = []
    for v in variants:
        json.dump({"variant": v, "runs": runs, "requests_per_run": len(tokens), "levels": results[v]},
                  open(os.path.join(run, v, "metrics.json"), "w"), indent=1)
        for c in levels:
            m = results[v][str(c)]
            rows.append({"variant": v, "concurrency": c, **{k: round(m[k], 5) for k in METRICS},
                         f"tps_change_vs_{reference}_pct":
                             round(100 * (m["tps"] / results[reference][str(c)]["tps"] - 1), 2)})
    with open(os.path.join(run, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(open(os.path.join(run, "summary.csv")).read())
    return 0


if __name__ == "__main__":
    sys.exit(greedy(*sys.argv[2:5]) if sys.argv[1] == "greedy" else summary(*sys.argv[2:7]))
