#!/bin/bash
#SBATCH --job-name=rl-fresh-grader
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=00:50:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$PWD/cache/hf"
export PYTHONPATH="$PWD/cache/teacher-grammar-v2:$PWD/cache/sft-peft-v1:$PWD/cache/python-v2${PYTHONPATH:+:$PYTHONPATH}"
runtime="$HOME/projects/mlsys/.venv/bin/python"

run="$PWD/dev-20261203-sft-graph-a"
stage=review
sha256sum graph-v4/graph_pilot.py graph-v4/grader_pilot.py "$run/protocol.json"
if [[ "$stage" == review ]]; then
    PYTHONPATH="$PWD/lean:$PYTHONPATH" "$runtime" - "$run" <<'PY'
import json
from pathlib import Path
import sys

from verify import Verifier

run = Path(sys.argv[1])
checks = {
    "c6342_prime_product_split": (
        "(a b c p : ℕ) (hp : Nat.Prime p) (h : p ∣ a * b * c) : p ∣ a ∨ p ∣ b ∨ p ∣ c",
        """  rcases hp.dvd_mul.mp h with hab | hc
  · rcases hp.dvd_mul.mp hab with ha | hb
    · exact Or.inl ha
    · exact Or.inr (Or.inl hb)
  · exact Or.inr (Or.inr hc)""",
    ),
    "c30462_no_residue_triple_mod_three": (
        "(m n k : Fin 3) : ¬ ((m.val + n.val + k.val) % 3 = 0 ∧ "
        "(m.val * n.val + m.val * k.val + n.val * k.val) % 3 = 1 ∧ "
        "(m.val * n.val * k.val) % 3 = 2)",
        "  fin_cases m <;> fin_cases n <;> fin_cases k <;> decide",
    ),
}
with Verifier(Path.cwd() / "cache/lean-runtime", run / "blind-lean") as verifier:
    evidence = {name: {"statement": statement, "proof": proof, "verdict": verifier.check(statement, proof)}
                for name, (statement, proof) in checks.items()}
with (run / "blind-checks.json").open("x") as stream:
    json.dump(evidence, stream, indent=2, ensure_ascii=False)
print(json.dumps({name: check["verdict"]["status"] for name, check in evidence.items()}), flush=True)
PY
fi
"$runtime" graph-v4/graph_pilot.py "$stage" --root "$PWD" --run "$run"
if [[ "$stage" == continue ]]; then
    "$runtime" graph-v4/graph_pilot.py recount --root "$PWD" --run "$run"
fi
