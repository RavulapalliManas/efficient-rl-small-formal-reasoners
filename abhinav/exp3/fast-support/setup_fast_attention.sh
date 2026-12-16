#!/usr/bin/env bash
# Install only the new kernels, with the known working Torch stack read-only.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
base="$HOME/.venvs/lean-prover-exp3-qwen35"
overlay="$HOME/.venvs/lean-prover-exp3-qwen35-fast"
base_site="$base/lib/python3.12/site-packages"
[[ -x "$base/bin/python" && -d "$base_site" ]]
if [[ ! -x "$overlay/bin/python" ]]; then
  python3 -m venv "$overlay"
fi
python="$overlay/bin/python"
overlay_site="$("$python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
printf '%s\n' "$base_site" > "$overlay_site/exp3-base-stack.pth"
(cd "$here/wheels" && sha256sum --check --quiet SHA256SUMS)
"$python" -m pip install --no-index --no-deps "$here/wheels/"*.whl
"$python" -m pip check
"$python" - <<'PY'
from importlib.metadata import version
import torch
import triton
from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
assert torch.__version__ == "2.8.0+cu128" and torch.compiled_with_cxx11_abi()
assert triton.__version__ == "3.4.0"
assert version("fla-core") == "0.4.2"
assert callable(causal_conv1d_fn) and callable(causal_conv1d_update)
print("Offline kernel installation and causal-conv1d ABI import passed.", flush=True)
PY
