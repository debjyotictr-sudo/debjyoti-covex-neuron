"""Print which nkilib this environment imports and whether it is the feat/qwen3-decode-tps build.

  python which_nkilib.py [--require-fork]     # with --require-fork, exit 1 unless the fork is found
"""

import importlib.util
import os
import sys

spec = importlib.util.find_spec("nkilib")
if spec is None:
    print("nkilib: not importable")
    sys.exit(1)
root = list(spec.submodule_search_locations)[0]
kernel = os.path.join(root, "experimental", "transformer", "attention_block_tkg.py")
fork = os.path.exists(kernel) and "__QWEN3_TPS_FORK__ = True" in open(kernel, encoding="utf-8").read()
print("nkilib:", root)
print("qwen3-decode-tps fork:", "yes" if fork else "no")
print("NKILIB_FORCE_BUNDLED_LIBRARY:", os.environ.get("NKILIB_FORCE_BUNDLED_LIBRARY") or "(unset)")
if "--require-fork" in sys.argv and not fork:
    sys.exit(1)
