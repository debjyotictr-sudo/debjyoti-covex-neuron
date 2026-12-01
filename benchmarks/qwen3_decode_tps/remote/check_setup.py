"""Stop unless this machine and environment match the experiment in plan_setup.sh.

  <vllm venv>/bin/python check_setup.py <model_dir> <instance_type> <vllm> <vllm_neuron> <revision> <model id> <shape>

Checks the instance type, the vLLM and vLLM Neuron versions, and the model (shape,
BF16, and the pinned revision recorded by download_model.sh).
"""

import importlib.metadata
import json
import os
import sys
import urllib.request

model_dir, instance, vllm_version, plugin_version, revision, model_id, want_shape = sys.argv[1:8]
problems = []


def instance_type():
    if os.environ.get("CHECK_SETUP_INSTANCE"):                  # for tests off AWS
        return os.environ["CHECK_SETUP_INSTANCE"]
    token = urllib.request.urlopen(urllib.request.Request(
        "http://169.254.169.254/latest/api/token", method="PUT",
        headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"}), timeout=5).read().decode()
    return urllib.request.urlopen(urllib.request.Request(
        "http://169.254.169.254/latest/meta-data/instance-type",
        headers={"X-aws-ec2-metadata-token": token}), timeout=5).read().decode()


def expect(what, got, want, ok=None):
    good = got == want if ok is None else ok
    print(f"{'ok  ' if good else 'BAD '} {what}: {got} (expected: {want})")
    if not good:
        problems.append(what)


expect("instance type", instance_type(), instance)
for package, want in (("vllm", vllm_version), ("vllm-neuron", plugin_version)):
    try:
        got = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        got = "not installed"
    expect(package, got, want, got == want or got.startswith(want + "+"))
cfg = json.load(open(os.path.join(model_dir, "config.json")))
shape = (cfg.get("hidden_size"), cfg.get("num_hidden_layers"), cfg.get("num_attention_heads"),
         cfg.get("num_key_value_heads"), cfg.get("head_dim"))
expect("model shape (hidden, layers, q heads, kv heads, head dim)", shape, tuple(int(x) for x in want_shape.split(",")))
expect("model dtype", cfg.get("torch_dtype") or cfg.get("dtype"), "bfloat16")
record = os.path.join(os.environ.get("RESULTS_DIR", "."), "model_" + model_id.replace("/", "--") + ".txt")
got = open(record).read().split()[-1] if os.path.exists(record) else "no download record"
expect("model revision", got, revision)
if problems:
    print("SETUP DOES NOT MATCH: " + ", ".join(problems))
    sys.exit(1)
print("setup matches: instance, versions and model")
