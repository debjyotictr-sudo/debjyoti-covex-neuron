# The experiment setup (load harness and validation settings).
# Every end-to-end test sources this file. These values are fixed on purpose: no environment overrides.
PLAN_INSTANCE="trn2.48xlarge"
PLAN_MODEL="Qwen/Qwen3-8B"                                        # the model in the plan's harness command
PLAN_MODEL_REVISION="b968826d9c46dd6066d109eabc6255188de91218"
PLAN_MODEL_SHAPE="4096,36,32,8,128"                               # hidden, layers, q heads, kv heads, head dim
PLAN_VLLM="0.29.0"                                                # our choice: the version the patch is made for
PLAN_VLLM_NEURON="0.29.0.1.2.0"
PLAN_TP=4
PLAN_MAX_NUM_SEQS=64
PLAN_MAX_MODEL_LEN=16384
PLAN_NEURON_CONFIG='{"num_seqs_buckets":[8,16,32,64],"on_device_sampling_config":{"temperature":1.0}}'
PLAN_NUM_PROMPTS=512
PLAN_CONCURRENCY="8 32 64"
PLAN_RUNS=3                                                       # the median of the runs is reported
PLAN_GREEDY_PROMPTS=64
PLAN_GREEDY_TOKENS=512
# One flag is added to the plan's command: every level and run reuses the same prompt file, so with
# prefix caching on, later runs would hit the cache of earlier ones.
PLAN_SERVER_ARGS=(--tensor-parallel-size "$PLAN_TP" --max-num-seqs "$PLAN_MAX_NUM_SEQS"
                  --max-model-len "$PLAN_MAX_MODEL_LEN" --no-enable-prefix-caching)
# The instance is launched without EFA interfaces, and the plugin otherwise stops at startup while
# picking one. The skip only leaves FI_EFA_IFACE unset; all ranks run on one instance.
# Applies to every setting, and the report states it.
export NEURON_SKIP_EFA_AFFINITY=1
