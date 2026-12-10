"""Pinned Lean replay for V4 theorem headers and proof bodies inside a B200 job."""

import argparse
import json
import os
import re
import select
import statistics
import subprocess
import tempfile
import textwrap
import time
from pathlib import Path


HEADER = (
    "import Mathlib\nimport Aesop\nset_option maxHeartbeats 400000\n"
    "open BigOperators Real Nat Topology Rat\n"
)
MATHLIB = "29dcec074de168ac2bf835a77ef68bbe069194c5"
TARGET = "RlGraderPilotTarget"
AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
FORBIDDEN = re.compile(
    r"\b(sorry|admit|axiom|unsafe|native_decide|set_option|run_tac|run_conv|by_elab|"
    r"run_cmd|run_elab|run_meta|observe|hint|library_search)\b|#|\b(exact|apply|rw|rw_search)\?"
)
TARGET_GUARD = (
    f'run_cmd do\n  if (← Lean.getEnv).contains ("{TARGET}".toName) then\n'
    '    throwError "TARGET_PRESENT"\n'
)


IDENTIFIER_CHAR = re.compile(r"[\w'.!?₀-₉ₐ-ₜᵢ-ᵪ]")
CHAR_LITERAL = re.compile(r"'(?:\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F]+\}|.)|[^\\'\n])'")


def lean_code(text):
    """Keep literals and remove line and nested block comments, as in the public verifier.

    Character literals ('"') and raw strings (r"\") are literals too. Without them a quote inside one opened a string
    here that Lean never opened, and a later `--` then hid real code from FORBIDDEN (EXP-034 code review).
    """
    out, i, depth, in_string = [], 0, 0, False
    while i < len(text):
        pair = text[i:i + 2]
        after_identifier = i > 0 and IDENTIFIER_CHAR.match(text[i - 1]) is not None
        if depth:
            if pair in ("/-", "-/"):
                depth += 1 if pair == "/-" else -1
                i += 2
            else:
                out.append("\n" if text[i] == "\n" else " ")
                i += 1
        elif in_string:
            if text[i] == "\\":
                out.append(pair)
                i += 2
            else:
                in_string = text[i] != '"'
                out.append(text[i])
                i += 1
        elif pair == "/-":
            depth, i = 1, i + 2
            out.append(" ")
        elif pair == "--":
            end = text.find("\n", i + 2)
            i = len(text) if end < 0 else end
        elif text[i] == "'" and not after_identifier and (literal := CHAR_LITERAL.match(text, i)):
            out.append(literal.group())
            i = literal.end()
        elif pair == 'r"' and not after_identifier:
            end = text.find('"', i + 2)  # A raw string has no escapes and ends at the next quote.
            end = len(text) if end < 0 else end + 1
            out.append(text[i:end])
            i = end
        else:
            in_string = text[i] == '"'
            out.append(text[i])
            i += 1
    return "".join(out)


def declaration(statement, body):
    """Bind each candidate to the caller's original statement."""
    statement = re.sub(r"^\s*(theorem|lemma)\s+(?:«[^»]+»|[^\s(:]+)\s*", "", statement).strip()
    statement = re.sub(r":=\s*(?:by\s*)?(?:sorry)?\s*$", "", statement).rstrip()
    body = body.strip("\n")
    if re.match(r"^\s*by\b", body):
        body = re.sub(r"^\s*by[ \t]*", "", body, count=1).lstrip("\n")
    body = textwrap.indent(textwrap.dedent(body), "  ")
    header = f"theorem {TARGET} {statement} := by\n"
    return header + (body + "\n" if body else ""), header.count("\n")


def one_command_check(source):
    """Use the pinned Lean parser before asking Lean to accept a generated declaration."""
    escapes = {"\\": "\\\\", '"': '\\"', "\n": "\\n", "\t": "\\t"}
    literal = '"' + "".join(escapes.get(char, f"\\x{ord(char):02x}" if ord(char) < 32 else char)
                            for char in source) + '"'
    return (
        f'run_cmd do\n  let ictx := Lean.Parser.mkInputContext {literal} "<candidate>"\n'
        "  let env ← Lean.getEnv\n  let options ← Lean.getOptions\n"
        "  let currNamespace ← Lean.getCurrNamespace\n  let openDecls ← Lean.getOpenDecls\n"
        "  let pmctx : Lean.Parser.ParserModuleContext := { env := env, options := options, "
        "currNamespace := currNamespace, openDecls := openDecls }\n"
        "  let (_, state, messages) := Lean.Parser.parseCommand ictx pmctx {} {}\n"
        "  let (stx, _, _) := Lean.Parser.parseCommand ictx pmctx state messages\n"
        "  unless stx.isOfKind ``Lean.Parser.Command.eoi do\n"
        '    throwError "PILOT_EXTRA_COMMAND"\n'
    )


def reported_axioms(messages, line):
    reports = [m["data"].strip() for m in messages
               if m.get("severity") in ("info", "information") and m.get("pos", {}).get("line") == line]
    if len(reports) != 1:
        return None
    name = rf"'?{TARGET}'?"
    if re.fullmatch(name + " does not depend on any axioms", reports[0]):
        return []
    match = re.fullmatch(name + r" depends on axioms:\s*\[([^\]]*)\]", reports[0], re.S)
    return [item.strip() for item in match.group(1).split(",") if item.strip()] if match else None


class LeanSetupError(RuntimeError):
    """A failed import or launch before the candidate reaches Lean."""


class Verifier:
    """Reuse an immutable imported environment for independent proofs."""

    def __init__(self, runtime, output, timeout=20, backend=None):
        if not os.environ.get("SLURM_JOB_ID"):
            raise RuntimeError("Use the Lean verifier inside Slurm")
        root = Path(runtime).resolve()
        self.output = Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        lean_home = root / "lean-4.10.0-rc1-linux"
        self.lean = lean_home / "bin/lean"
        mathlib = root / "mathlib"
        self.repl = root / "repl/.lake/build/bin/repl"
        self.backend = backend or ("warm" if self.repl.is_file() else "cold")
        self.lean_version = subprocess.check_output([self.lean, "--version"], text=True, timeout=10).strip()
        self.mathlib_revision = subprocess.check_output(
            ["git", "-C", mathlib, "rev-parse", "HEAD"], text=True, timeout=10).strip()
        if ("version 4.10.0-rc1" not in self.lean_version or "commit 3b58e0649156" not in self.lean_version
                or self.mathlib_revision != MATHLIB):
            raise RuntimeError("Lean or mathlib differs from EXP-031")
        paths = [mathlib / ".lake/build/lib", *sorted((mathlib / ".lake/packages").glob("*/.lake/build/lib"))]
        self.env = {name: os.environ[name] for name in ("LANG", "LC_ALL", "LD_LIBRARY_PATH", "TMPDIR")
                    if name in os.environ}
        self.env.update(LEAN_SYSROOT=str(lean_home), LEAN_PATH=os.pathsep.join(map(str, paths)),
                        LEAN_NUM_THREADS="1", PATH=str(self.lean.parent) + os.pathsep + os.defpath)
        self.proc = self.log = self.base = None
        self.buffer = b""
        self.uses = 0
        self.lean_calls = 0
        self.lean_processes = 0
        self.setup_seconds = 0.0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self.proc is not None:
            self.proc.kill()
            self.proc.wait()
            self.proc.stdin.close()
            self.proc.stdout.close()
        if self.log is not None:
            self.log.close()
        self.proc = self.log = self.base = None
        self.buffer = b""

    def _send(self, command, timeout, env=None):
        deadline = time.monotonic() + timeout
        self.lean_calls += 1
        request = {"cmd": command}
        if env is not None:
            request["env"] = env
        self.proc.stdin.write((json.dumps(request, ensure_ascii=False) + "\n\n").encode())
        self.proc.stdin.flush()
        while b"\n\n" not in self.buffer.lstrip(b"\n"):
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self.proc.stdout], [], [], remaining)[0]:
                raise TimeoutError("Lean REPL command timed out")
            data = os.read(self.proc.stdout.fileno(), 65536)
            if not data:
                raise EOFError("Lean REPL closed its output")
            self.buffer += data
            if len(self.buffer) > 4 * 1024 * 1024:
                raise ValueError("Lean REPL response exceeded 4 MiB")
        message, _, self.buffer = self.buffer.lstrip(b"\n").partition(b"\n\n")
        return json.loads(message)

    def _open_warm(self):
        self.close()
        started = time.monotonic()
        self.log = (self.output / "lean-repl.stderr.log").open("ab")
        try:
            self.proc = subprocess.Popen(["stdbuf", "-oL", str(self.repl)], env=self.env,
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log)
            self.lean_processes += 1
            response = self._send(HEADER, 90)
            if "env" not in response or any(m.get("severity") == "error" for m in response.get("messages", [])):
                raise LeanSetupError(f"Warm Lean import failed: {json.dumps(response)[:1200]}")
            self.base, self.uses = response["env"], 0
        except (OSError, EOFError, ValueError) as exc:
            raise LeanSetupError(f"Warm Lean startup failed: {exc}") from exc
        finally:
            self.setup_seconds += time.monotonic() - started

    def _run(self, command):
        if self.backend == "warm":
            if self.proc is None or self.uses >= 64:
                self._open_warm()
            response = self._send(command, self.timeout, self.base)
            self.uses += 1
            messages = response.get("messages", [])
            if "env" not in response and not messages:
                messages = [{"severity": "error", "data": response.get("message", "Lean did not return an environment")}]
            return messages, 0
        self.lean_calls += 1
        self.lean_processes += 1
        with tempfile.TemporaryDirectory(prefix="lean-", dir=self.output) as directory:
            path = Path(directory) / "Candidate.lean"
            path.write_text(HEADER + command)
            result = subprocess.run([self.lean, "--json", "-j1", "-M2048", path], env=self.env,
                                    capture_output=True, text=True, timeout=self.timeout)
        messages = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
        for message in messages:
            if "pos" in message:
                message["pos"]["line"] -= HEADER.count("\n")
                if message["pos"]["line"] <= 0 and message.get("severity") == "error":
                    raise LeanSetupError(f"Cold Lean import failed: {message.get('data')}")
        if result.returncode and not messages:
            messages = [{"severity": "error", "data": (result.stderr or result.stdout).strip()}]
        return messages, result.returncode

    def check(self, statement, body):
        """Check a binder-and-goal or theorem header with a tactic-only proof body."""
        return self._verify(statement, body, diagnostics=False)

    def state(self, statement, prefix=""):
        """Get diagnostic open goals after a proof prefix. This never issues a proof verdict."""
        return self._verify(statement, prefix, diagnostics=True)

    def _verify(self, statement, body, diagnostics):
        started = time.monotonic()
        prior_calls = self.lean_calls
        prior_processes = self.lean_processes
        if FORBIDDEN.search(lean_code(body)):
            return {"status": "forbidden_construct", "first_error": "Unsupported proof construct", "lean_calls": 0,
                    "lean_processes": 0, "wall_seconds": time.monotonic() - started}
        if not diagnostics and not body.strip():
            return {"status": "empty", "first_error": "No proof body was emitted", "lean_calls": 0,
                    "lean_processes": 0, "wall_seconds": time.monotonic() - started}
        candidate, body_line = declaration(statement, body)
        trace_line = candidate.count("\n") + 1
        if diagnostics:
            candidate += "  trace_state\n  all_goals sorry\n"
        guard = TARGET_GUARD + one_command_check(candidate)
        command = candidate
        axiom_line = candidate.count("\n") + 1
        if not diagnostics:
            command += f"#print axioms {TARGET}\n"
        try:
            # Check the parser in a separate immutable environment before executing a candidate.
            guard_messages, guard_code = self._run(guard)
            guard_failed = guard_code != 0 or any(m.get("severity") == "error" for m in guard_messages)
            if guard_failed:
                messages, code = guard_messages, 1
            else:
                messages, code = self._run(command)
        except LeanSetupError as exc:
            self.close()
            messages, code = [{"severity": "error", "data": str(exc)}], None
            status = "setup_error"
        except (TimeoutError, subprocess.TimeoutExpired) as exc:
            self.close()
            messages, code = [{"severity": "error", "data": str(exc)}], None
            status = "timeout"
        except (EOFError, BrokenPipeError, json.JSONDecodeError, ValueError) as exc:
            self.close()
            messages, code = [{"severity": "error", "data": str(exc)}], None
            status = "crash"
        else:
            status = None
        errors = [m for m in messages if m.get("severity") == "error"]
        record = {"first_error": errors[0].get("data") if errors else None, "messages": messages,
                  "first_error_body_line": None, "wall_seconds": time.monotonic() - started,
                  "lean_calls": self.lean_calls - prior_calls, "lean_processes": self.lean_processes - prior_processes,
                  "backend": self.backend}
        if errors and status is None and not guard_failed and errors[0].get("pos", {}).get("line", 0) > body_line:
            record["first_error_body_line"] = errors[0]["pos"]["line"] - body_line
        if diagnostics:
            info = [m.get("data", "").strip() for m in messages
                    if m.get("severity") in ("info", "information") and m.get("pos", {}).get("line") == trace_line]
            available = not errors and code == 0 and len(info) == 1 and info[0] not in ("", "no goals")
            return dict(record, status=status or ("state" if available else "state_unavailable"),
                        goals=info if available else [])
        axioms = reported_axioms(messages, axiom_line) if status is None and not guard_failed else None
        accepted = code == 0 and not errors and axioms is not None and set(axioms) <= AXIOMS
        return dict(record, status=status or ("accepted" if accepted else "rejected"), axioms=axioms)


def smoke(runtime, output, backend=None):
    """Check known answers and compare fresh with pooled REPL verdicts."""
    controls = [
        ("identity", "(a : ℕ) : a = a", "rfl", "accepted"),
        ("alternate", "(a : ℕ) : a = a", "exact Eq.refl a", "accepted"),
        ("mathlib", "(n : ℕ) : n + 0 = n", "exact Nat.add_zero n", "accepted"),
        ("mistake", ": False", "exact True.intro", "rejected"),
        ("incomplete", "(p q : Prop) (hp : p) (hq : q) : p ∧ q", "constructor\n· exact hp", "rejected"),
        ("placeholder", ": False", "sorry", "forbidden_construct"),
    ]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows, modes = [], {}
    selected = ("fresh_repl", "warm") if backend == "repl-parity" else (backend,) if backend else ("cold", "warm")
    for mode in selected:
        if mode == "warm" and backend is None and not (Path(runtime) / "repl/.lake/build/bin/repl").is_file():
            continue
        started = time.monotonic()
        timings = []
        with Verifier(runtime, output / mode, backend="warm" if mode == "fresh_repl" else mode) as verifier:
            for name, statement, body, expected in controls:
                result = verifier.check(statement, body)
                rows.append(dict(result, case=name, expected=expected, mode=mode))
                timings.append(result["wall_seconds"])
                if mode == "fresh_repl":
                    verifier.close()
            for name, prefix, expected_goal in (("initial_goal", "", "⊢ p ∧ q"),
                                                ("remaining_goal", "constructor\n· exact hp", "⊢ q")):
                result = verifier.state("(p q : Prop) (hp : p) (hq : q) : p ∧ q", prefix)
                matches = any(expected_goal in goal.splitlines() for goal in result.get("goals", []))
                rows.append(dict(result, case=name, expected="state", goal_matches=matches, mode=mode))
                if mode == "fresh_repl":
                    verifier.close()
            modes[mode] = {"wall_seconds": time.monotonic() - started, "setup_seconds": verifier.setup_seconds,
                           "median_case_seconds": statistics.median(timings), "lean_calls": verifier.lean_calls,
                           "lean_processes": verifier.lean_processes, "lean_version": verifier.lean_version,
                           "mathlib": verifier.mathlib_revision}
    passed = all(row["status"] == row["expected"] and row.get("goal_matches", True) for row in rows)
    parity = None
    if backend == "repl-parity":
        fields = ("case", "status", "first_error", "first_error_body_line", "axioms", "goals")
        fresh = [tuple(row.get(key) for key in fields) for row in rows if row["mode"] == "fresh_repl"]
        warm = [tuple(row.get(key) for key in fields) for row in rows if row["mode"] == "warm"]
        parity = fresh == warm
        passed &= parity
    report = {"all_expected": passed, "verdict_parity": parity, "modes": modes, "cases": rows}
    (output / "lean-smoke.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"all_expected": passed, "verdict_parity": parity, "modes": modes}), flush=True)
    if not passed:
        raise SystemExit("Lean verifier did not match known controls")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runtime", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true", required=True)
    parser.add_argument("--backend", choices=("cold", "warm", "repl-parity"))
    args = parser.parse_args()
    smoke(args.runtime, args.output, args.backend)
