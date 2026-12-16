#!/usr/bin/env bash
#SBATCH --job-name=lean-context-probe
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --mem=12G
#SBATCH --cpus-per-task=2
#SBATCH --time=00:08:00
#SBATCH --output=lean-context-probe-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH="$HOME/.local/share/lean-prover-b200/lean-4.10.0-rc1-linux/bin:$PATH"
"$HOME/.venvs/lean-prover-b200/bin/python" -u - <<'PY'
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

sys.path[:0] = [str(Path('repo/scripts') / sub) for sub in ('train', 'eval', 'audit', 'data')]
from bench_lean_verifier import Repl, repl_output
from rl_components.environment import anonymous_header, close_repl
from verify_external_proofs import HEADER

mathlib = Path('mathlib4').resolve()
roots = [mathlib / '.lake/build/lib', mathlib / '.lake/build/lib/lean']
for glob in ('.lake/packages/*/.lake/build/lib', '.lake/packages/*/.lake/build/lib/lean'):
    roots.extend(sorted(mathlib.glob(glob)))
lean = Path(os.environ['PATH'].split(':', 1)[0]) / 'lean'
env = dict(os.environ, LEAN_PATH=os.pathsep.join(str(p) for p in roots if p.is_dir()),
           LEAN_SYSROOT=str(lean.parent.parent))
ctx = SimpleNamespace(repl=Path('repl-v4.10.0-rc1/.lake/build/bin/repl').resolve(), repl_env=env)
header = re.sub(r'(?m)^open .*\n', '', HEADER) + 'set_option autoImplicit false\n'
path = Path('protected-test-setup-2304')
rows = {r['problem_id']: r for r in json.loads((path/'panel.json').read_text())['rows']}
moves = {
    'r2566': 'have check_context := @d',
    'r3519': 'have check_context := @ref',
    'r2353': 'have check_context := (Icc 1 2023 : Finset ℕ)',
}
repl = Repl(ctx, Path(f"lean-context-probe-{os.environ['SLURM_JOB_ID']}.stderr"))
try:
    def send(req):
        return repl.send(req, 30)[0]
    base = send({'cmd':header})['env']
    for pid, move in moves.items():
        item = rows[pid]
        prefix = item['source_context']['prefix']
        universes, root = anonymous_header(f"theorem test_{pid} {item['statement']}")
        goal = universes + root + ' := by\n  sorry'
        for label in ('inline', 'preloaded'):
            env_id = base
            command = prefix + goal
            if label == 'preloaded':
                context = send({'cmd':prefix,'env':base})
                code, msg = repl_output(context)
                assert code == 0 and not context.get('sorries'), msg
                env_id = context['env']
                command = goal
            response = send({'cmd':command,'env':env_id})
            code, msg = repl_output(response)
            assert code == 0 and len(response.get('sorries',[])) == 1, msg
            reply = send({'tactic':move,'proofState':response['sorries'][0]['proofState']})
            code, msg = repl_output(reply)
            print(json.dumps({'problem':pid,'mode':label,'goal_opened':True,'tactic':move,
                              'tactic_accepted': code == 0 and 'goals' in reply and not reply.get('sorries'),
                              'messages':msg[:350]}, ensure_ascii=False))
finally:
    close_repl(repl)
PY
