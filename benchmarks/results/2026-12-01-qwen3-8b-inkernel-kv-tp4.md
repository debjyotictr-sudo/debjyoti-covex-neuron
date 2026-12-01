# Qwen3-8B, TP4: in-kernel KV cache write on Trn2 (2026-12-01)

**Result: +2.52% output tokens/s at concurrency 8, below the bar for a merge.** This branch records the
work; it is not a request to merge.

## Change

With `VLLM_NEURON_QWEN3_INKERNEL_KV=1`, Qwen3 decode lets `attention_block_tkg` write the new keys and
values into the KV cache (`update_cache=True` with `kv_cache_update_idx`), replacing the cache update in
the graph. It runs with 2 KV heads per rank at TP4, using the nki-library installed on the machine image
(no kernel change). The setting is off by default.

The branch starts at `release-0.29.0.1.2.0`. The three changed plugin files are byte-identical to the
ones tested. The same change also adds `VLLM_NEURON_QWEN3_FUSE_MLP_NORM` (off by default), which fuses the
residual add and normalization into the MLP kernel. **That second setting has not been run on Trainium**
and is not part of the result below.

## Setup

| Setting | Value |
|---|---|
| Hardware | trn2.48xlarge (Spot) |
| Machine image | Deep Learning AMI Neuron PyTorch Inference vLLM 0.29.0.1.2.0 (Ubuntu 24.04), SDK 2.33.1 (2026-11-12) |
| Software | vLLM 0.29.0, vLLM Neuron 0.29.0.1.2.0 |
| Model | Qwen/Qwen3-8B @ `b968826d9c46dd6066d109eabc6255188de91218`, BF16 |
| Server | tensor parallel 4, max-num-seqs 64, max-model-len 16384, buckets 8/16/32/64, on-device sampling at temperature 1.0, prefix caching off |
| Environment | `NEURON_SKIP_EFA_AFFINITY=1` for both sides (no EFA interfaces attached) |
| Workload | 512 GSM8K-based prompts, 256-1024 input and 512-2048 output tokens requested (fixed per prompt), temperature 1.0, `--ignore-eos` |
| Load | concurrency 8, 3 runs per side, median reported; stock first, then K1, on one instance |

**Baseline:** the stock plugin installed on the machine image, with the patch removed. It is not a build of
an `upstream-main` commit.

## Stock against K1

| Metric (median of 3 runs) | Stock | K1 | Change |
|---|---|---|---|
| Output tokens/s | 398.32 | 408.36 | +2.52% |
| ITL mean (ms) | 19.88 | 19.39 | -2.5% |
| TTFT p50 (ms) | 94.6 | 93.6 | -1.1% |
| TTFT p95 (ms) | 95.5 | 94.7 | -0.8% |
| E2E p50 (s) | 27.03 | 26.36 | -2.5% |
| E2E p95 (s) | 38.75 | 37.80 | -2.4% |
| Requests/s | 0.301 | 0.308 | +2.5% |
| TPOT p50 (ms) | 19.88 | 19.39 | -2.5% |
| TPOT p99 (ms) | 20.05 | 19.56 | -2.4% |

| Output tokens/s by run | 1 | 2 | 3 |
|---|---|---|---|
| Stock | 398.3 | 398.3 | 397.8 |
| K1 | 408.4 | 408.4 | 407.9 |

All 512 requests completed in each of the 6 runs, with output lengths matching the workload.

### By prompt length

Tokens/s **per request** after its first token, while sharing the server with 7 others. Server throughput
cannot be split by length because lengths run together. Median request per group and run, then the
median of 3 runs.

| Prompt tokens | Prompts | Stock | K1 | Change |
|---|---|---|---|---|
| 289-400 | 36 | 50.33 | 51.61 | +2.53% |
| 401-512 | 64 | 50.31 | 51.58 | +2.52% |
| 513-640 | 91 | 50.33 | 51.60 | +2.53% |
| 641-768 | 100 | 50.33 | 51.61 | +2.53% |
| 769-896 | 87 | 50.28 | 51.55 | +2.52% |
| 897-1024 | 134 | 50.31 | 51.58 | +2.53% |

Taking each prompt's median over 3 runs, K1 was faster for all 512 prompts (2.17% to 2.72%).

## Correctness

- Path check: the server log shows the in-kernel KV path in use and no fallback.
- Greedy outputs: 64 of 64 prompts (512 tokens requested) identical to stock run in the same session.

## Not tested

- GSM8K accuracy and logprob drift.
- The patched plugin with both settings off, on Trainium.
- Any concurrency other than 8. At max-model-len 16384, this server setup ran at most 11 requests at once
  (KV cache limit in the server log), so higher levels need a different capacity setting.
- Other models or parallelism settings.

## Related observation: context limit (stock only, not part of this change)

On stock, lowering only `--max-model-len` from 16384 to 4096 changed throughput as follows
(concurrency 8, first 64 prompts, longest prompt plus output 3,019 tokens, 3 runs per limit, one instance):

| Metric | 16384 | 4096 | Change |
|---|---|---|---|
| Output tokens/s | 372.1 | 549.0 | +47.55% |
| ITL mean (ms) | 19.85 | 13.44 | -32% |
| E2E p50 (s) | 26.62 | 18.05 | -32% |

This is a server setting, not a speedup from this branch. It limits each request to 4,096 tokens, and
generated text was not compared between the two limits. This shorter run is not comparable with the
512-prompt throughput above. It suggests that decode work follows the configured limit rather than the
context in use; the branches working on dynamic flash-attention early exit may be relevant.

## Reproduce

On a trn2.48xlarge with the image above, with a data volume mounted at `/mnt/tps` and the folders under it
(`models`, `results`, `tmp`, `workload`, `venvs`) created. Run from
`benchmarks/qwen3_decode_tps/remote/`.

```bash
bash download_model.sh Qwen/Qwen3-8B b968826d9c46dd6066d109eabc6255188de91218
/mnt/tps/venvs/tools/bin/pip install -q pyarrow transformers jinja2
/mnt/tps/venvs/tools/bin/python build_rollouts.py /mnt/tps/models/Qwen--Qwen3-8B /mnt/tps/workload/v1

export VLLM_VENV=/opt/aws_neuronx_venv_pytorch_inference_vllm_0_29_0_1_2_0
export MODEL_DIR=/mnt/tps/models/Qwen--Qwen3-8B WORKLOAD=/mnt/tps/workload/v1
BENCH_CONCURRENCY=8 VARIANTS="stock kv" bash bench_variants.sh <run-name>

bash ctx_test.sh <run-name-2>      # the context-limit observation
```

`bench_variants.sh` applies and removes the patch on the installed plugin
(`../patches/qwen3_decode_flags.patch`, only if the files match the expected originals), checks the
instance, versions and model, and does not time K1 unless its greedy outputs match stock. Without
`BENCH_CONCURRENCY` it runs concurrency 8, 32 and 64.

These commands are collected from the test scripts; this folder layout has not been run as a whole.
