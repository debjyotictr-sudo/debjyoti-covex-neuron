"""On the instance: build the plan's fixed rollout workload from GSM8K with the model's tokenizer.

  python build_rollouts.py <model_dir> <out_dir>        (needs huggingface_hub, pyarrow, transformers)

Writes rollouts.jsonl (512 prompts of 256-1024 input tokens, each with an output length of
512-2048), greedy_64.jsonl (64 different prompts) and gsm8k_test.jsonl (the 1,319 test questions).
A prompt is a few worked examples followed by one question; every question is used once, and the
GSM8K test questions are never used in prompts.
"""

import hashlib
import json
import os
import random
import sys

SPEC = {"seed": 1234, "input_tokens": [256, 1024], "output_tokens": [512, 2048],
        "files": {"rollouts.jsonl": 512, "greedy_64.jsonl": 64}}
GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"


def make_prompt(examples, question):
    parts = [f"Question: {e['question']}\nAnswer: {e['answer']}\n" for e in examples]
    return "\n".join(parts + [f"Question: {question}\nAnswer:"])


def build(questions, pool, count_tokens, spec):
    rng = random.Random(spec["seed"])
    lo, hi = spec["input_tokens"]
    order = list(questions)
    rng.shuffle(order)
    stream = iter(order)
    files = {}
    for name, n in spec["files"].items():
        rows = []
        while len(rows) < n:
            question = next(stream, None)
            if question is None:
                raise SystemExit("not enough questions for this spec")
            target = rng.randint(lo, hi)
            shots, prompt = [], make_prompt([], question)
            for example in rng.sample(pool, len(pool)):
                longer = make_prompt(shots + [example], question)
                length = count_tokens(longer)
                if length > hi:
                    continue
                shots, prompt = shots + [example], longer
                if length >= target:
                    break
            length = count_tokens(prompt)
            if lo <= length <= hi:
                rows.append({"prompt": prompt, "output_tokens": rng.randint(*spec["output_tokens"]),
                             "input_tokens": length})
        files[name] = rows
    return files


def write_jsonl(path, rows):
    if os.path.exists(path):
        raise SystemExit(f"{path} exists; the workload is fixed, use a new directory to change it")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    model_dir, out = sys.argv[1:3]
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)

    def count_tokens(prompt):            # after the chat template, as `vllm bench serve` counts it
        text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                       add_generation_prompt=True, tokenize=False)
        return len(tok(text).input_ids)

    def load(split):
        path = hf_hub_download("openai/gsm8k", f"main/{split}-00000-of-00001.parquet",
                               repo_type="dataset", revision=GSM8K_REVISION)
        return pq.read_table(path).to_pylist()

    train, test = load("train"), load("test")
    files = build([r["question"] for r in train[1000:]], train[:1000], count_tokens, SPEC)
    os.makedirs(out, exist_ok=True)
    manifest = {"spec": SPEC, "gsm8k_revision": GSM8K_REVISION, "model_dir": model_dir, "sha256": {}}
    for name, rows in files.items():
        manifest["sha256"][name] = write_jsonl(os.path.join(out, name), rows)
    manifest["sha256"]["gsm8k_test.jsonl"] = write_jsonl(
        os.path.join(out, "gsm8k_test.jsonl"), [{"question": r["question"], "answer": r["answer"]} for r in test])
    json.dump(manifest, open(os.path.join(out, "manifest.json"), "w"), indent=1)
    print(json.dumps(manifest["sha256"], indent=1), f"\n{len(test)} test questions")


if __name__ == "__main__":
    main()
