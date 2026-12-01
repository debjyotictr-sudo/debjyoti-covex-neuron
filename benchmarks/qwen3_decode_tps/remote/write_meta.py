"""Called by bench_variants.sh: record the run's setup for make_report.py."""

import datetime
import json
import os
import sys

keys = ["instance", "model", "vllm", "vllm_neuron", "tp", "max_model_len", "max_num_seqs"]
out = os.environ["OUT"]
manifest = json.load(open(os.path.join(out, "workload_manifest.json")))
nkilib = open(os.path.join(out, "stock", "nkilib.txt")).read()
meta = dict(zip(keys, sys.argv[1:]), neuron_config=os.environ["PLAN_NEURON_CONFIG"], reference="stock",
            efa_affinity_skipped=os.environ.get("NEURON_SKIP_EFA_AFFINITY") == "1",
            benchmarked=os.environ["BENCHED"].split(), date=datetime.date.today().isoformat(),
            market=os.environ.get("INSTANCE_MARKET", "spot"),
            nkilib="fork" if "fork: yes" in nkilib else "as installed in the environment",
            input_tokens="%d-%d" % tuple(manifest["spec"]["input_tokens"]),
            output_tokens="%d-%d" % tuple(manifest["spec"]["output_tokens"]))
json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
