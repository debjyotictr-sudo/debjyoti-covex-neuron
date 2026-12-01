"""On the instance: record greedy outputs, or compare two recordings (greedy equivalence check).

  python greedy_outputs.py record <base_url> <model> <prompts.jsonl> <out.jsonl>
  python greedy_outputs.py compare <before.jsonl> <after.jsonl>     # exit 1 on any difference
"""

import json
import os
import sys
import urllib.request

MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "128"))


def record(url, model, prompts, out):
    with open(out, "w", newline="\n") as f:
        for i, line in enumerate(open(prompts)):
            body = {"model": model, "messages": [{"role": "user", "content": json.loads(line)["prompt"]}],
                    "temperature": 0, "max_tokens": MAX_TOKENS, "ignore_eos": True}
            req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=900) as r:
                text = json.load(r)["choices"][0]["message"]["content"]
            f.write(json.dumps({"i": i, "text": text}) + "\n")
    print(f"recorded {i + 1} outputs to {out}")


def compare(a, b):
    left = {r["i"]: r["text"] for r in map(json.loads, open(a))}
    right = {r["i"]: r["text"] for r in map(json.loads, open(b))}
    if not left or left.keys() != right.keys():
        print(f"DIFFERENT SETS: {len(left)} vs {len(right)} outputs")
        return 1
    diff = [i for i in left if left[i] != right[i]]
    print(f"{len(left) - len(diff)}/{len(left)} identical" + (f"; differ: {diff}" if diff else ""))
    return 1 if diff else 0


if __name__ == "__main__":
    if sys.argv[1] == "record":
        record(*sys.argv[2:6])
    else:
        sys.exit(compare(*sys.argv[2:4]))
