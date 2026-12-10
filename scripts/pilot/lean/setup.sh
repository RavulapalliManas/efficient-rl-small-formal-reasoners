#!/usr/bin/env bash
set -euo pipefail

# Use the exact EXP-031 toolchain, independent of other projects' Lean installations.
: "${SLURM_JOB_ID:?Run this setup through the B200 Slurm job}"
root=${1:?Usage: bash setup.sh RUNTIME_DIRECTORY}
mkdir -p "$root"
root=$(cd "$root" && pwd -P)
exec 9>"$root/setup.lock"
flock -w 30 9

version=4.10.0-rc1
mathlib_rev=29dcec074de168ac2bf835a77ef68bbe069194c5
repl_rev=37f85172abcf9e160089518913cb4114241a6970
archive="lean-$version-linux.tar.zst"
lean_home="$root/lean-$version-linux"
mathlib="$root/mathlib"
repl="$root/repl"

checkout() {
    local path=$1 url=$2 revision=$3
    if [[ ! -d "$path/.git" ]]; then
        git init -q "$path" || return 1
        git -C "$path" remote add origin "$url" || return 1
    fi
    if ! git -C "$path" rev-parse --verify -q HEAD >/dev/null; then
        timeout 180 git -C "$path" fetch --depth=1 origin "$revision" || return 1
        git -C "$path" checkout --detach FETCH_HEAD || return 1
    fi
    [[ $(git -C "$path" rev-parse HEAD) = "$revision" ]] || return 1
    [[ -z $(git -C "$path" status --porcelain --untracked-files=no) ]]
}

if [[ ! -x "$lean_home/bin/lean" ]]; then
    url="https://github.com/leanprover/lean4/releases/download/v$version/$archive"
    if [[ ! -f "$root/$archive" ]]; then
        curl --fail --location --retry 2 --connect-timeout 10 --max-time 200 \
            --output "$root/$archive.partial" "$url"
        mv "$root/$archive.partial" "$root/$archive"
    fi
    tar --zstd -xf "$root/$archive" -C "$root"
fi
export PATH="$lean_home/bin:$PATH"
lean --version | tee "$root/lean-version.txt"
grep -F 'version 4.10.0-rc1' "$root/lean-version.txt" >/dev/null
grep -F 'commit 3b58e0649156' "$root/lean-version.txt" >/dev/null

checkout "$mathlib" https://github.com/leanprover-community/mathlib4.git "$mathlib_rev"
[[ $(cat "$mathlib/lean-toolchain") = "leanprover/lean4:v$version" ]]
if [[ ! -f "$mathlib/.lake/build/lib/Mathlib.olean" ]]; then
    (cd "$mathlib" && timeout 700 lake exe cache get)
fi
if [[ ! -f "$mathlib/.lake/build/lib/Mathlib.olean" ]]; then
    printf 'The exact mathlib cache did not produce Mathlib.olean\n' >&2
    exit 1
fi

# Validate all recorded package revisions before certifying the cache layout.
python3 - "$mathlib" <<'PY'
import json
import subprocess
import sys
from pathlib import Path

mathlib = Path(sys.argv[1])
for package in json.loads((mathlib / 'lake-manifest.json').read_text())['packages']:
    path = mathlib / '.lake' / 'packages' / package['name']
    head = subprocess.check_output(['git', '-C', path, 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', path, 'status', '--porcelain', '--untracked-files=no'], text=True)
    if head != package['rev'] or dirty:
        raise SystemExit(f"mathlib package binding differs for {package['name']}")
PY

if [[ -x "$repl/.lake/build/bin/repl" ]]; then
    checkout "$repl" https://github.com/leanprover-community/repl.git "$repl_rev"
else
    if checkout "$repl" https://github.com/leanprover-community/repl.git "$repl_rev" \
        && (cd "$repl" && timeout 240 lake build repl); then
        printf 'Built pinned warm REPL\n'
    else
        printf 'Pinned warm REPL build failed. Fresh Lean invocation remains available.\n' >&2
    fi
fi
printf 'mathlib %s\n' "$mathlib_rev"
