#!/usr/bin/env bash
# Bootstrap the pinned Lean/mathlib runtime on the B200 inside an authorized Slurm job.
set -euo pipefail

: "${SLURM_JOB_ID:?Run this setup inside an authorized Slurm allocation}"

readonly lean_version='4.10.0-rc1'
readonly mathlib_commit='29dcec074de168ac2bf835a77ef68bbe069194c5'
readonly asset="lean-${lean_version}-linux.tar.zst"
readonly release_url="https://github.com/leanprover/lean4/releases/download/v${lean_version}/${asset}"
readonly project_root="${LEAN_PROJECT_ROOT:-$HOME/projects/lean-prover-b200}"
readonly runtime_root="${LEAN_RUNTIME_ROOT:-$HOME/.local/share/lean-prover-b200}"
readonly toolchain_dir="$runtime_root/lean-$lean_version-linux"
readonly mathlib_dir="$project_root/mathlib4"
readonly archive="$runtime_root/$asset"

case "$(uname -m)" in
  x86_64|amd64) ;;
  *) printf 'This pinned release is for x86_64 Linux; found %s\n' "$(uname -m)" >&2; exit 1 ;;
esac
case "$(uname -s)" in
  Linux) ;;
  *) printf 'This setup requires Linux.\n' >&2; exit 1 ;;
esac

for command in curl git tar zstd; do
  command -v "$command" >/dev/null 2>&1 || {
    printf 'Missing required command: %s\n' "$command" >&2
    exit 1
  }
done

mkdir -p "$runtime_root" "$project_root"

# Keep the archive until extraction succeeds so an interrupted download can resume.
if [[ ! -x "$toolchain_dir/bin/lean" || ! -x "$toolchain_dir/bin/lake" ]]; then
  curl --fail --location --retry 5 --retry-delay 2 --continue-at - \
    --output "$archive" "$release_url"
  tar --use-compress-program=zstd -xf "$archive" -C "$runtime_root"
fi

if [[ ! -x "$toolchain_dir/bin/lean" || ! -x "$toolchain_dir/bin/lake" ]]; then
  printf 'Lean archive did not contain the expected toolchain at %s\n' "$toolchain_dir" >&2
  exit 1
fi
export PATH="$toolchain_dir/bin:$PATH"
[[ "$(lean --version)" == *"version $lean_version"* ]] || {
  printf 'Unexpected Lean version: %s\n' "$(lean --version)" >&2
  exit 1
}

if [[ ! -d "$mathlib_dir/.git" ]]; then
  if [[ -e "$mathlib_dir" ]]; then
    printf 'Refusing to use non-git path at %s\n' "$mathlib_dir" >&2
    exit 1
  fi
  git clone https://github.com/leanprover-community/mathlib4.git "$mathlib_dir"
fi

cd "$mathlib_dir"
if [[ "$(git remote get-url origin)" != 'https://github.com/leanprover-community/mathlib4.git' ]]; then
  printf 'Unexpected mathlib origin in %s\n' "$mathlib_dir" >&2
  exit 1
fi
if [[ "$(git rev-parse HEAD)" != "$mathlib_commit" ]]; then
  git fetch origin "$mathlib_commit"
  git checkout --detach "$mathlib_commit"
fi
[[ "$(git rev-parse HEAD)" == "$mathlib_commit" ]] || {
  printf 'Mathlib checkout does not match the pinned commit.\n' >&2
  exit 1
}

# The cache command is safe to rerun; it fills only missing compiled artifacts.
lake exe cache get
printf 'import Mathlib\nimport Aesop\nexample : True := by aesop\n' | lake env lean --stdin

printf '\nLean %s and mathlib %s are ready at %s\n' \
  "$lean_version" "$mathlib_commit" "$mathlib_dir"
