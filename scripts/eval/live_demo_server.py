"""Serve a live proof demo: pick one of our questions, run one of our models against Lean, watch the state graph grow.

Run on cpu-angad bound to 127.0.0.1, and reach it from a laptop with `ssh -N -L PORT:127.0.0.1:PORT cpu-angad`.
Questions come from our own banks: --bank NAME=FILE.jsonl (natural_language_statement + formal_statement) or
--bank NAME=DIR (demo_episode problem files). A custom Lean statement is also accepted. No translation model is used.
Each run is one `demo_episode.py --problem` child process, so sampling and environment v2 settings are exactly the
evaluation ones. The child writes runs/<id>/out/trace.jsonl; the server tails it and streams every event to the page
(server-sent events), adding loop markers per attempt:
  repeat  - the same action (whitespace-normalised) was already tried at the same goal state in this attempt;
  revisit - the attempt returns to a goal state it reached before;
  stall   - the goal state stays unchanged for 3 or more consecutive steps.
Goal states compare up to renaming of context variables (render_proof_graph.canonical).
One run at a time: one writer per output directory and one model in memory.
Peak: this server < 200 MB; one child holds the FP32 0.5B model (about 2 GiB) and one Lean REPL (up to 4 GiB).
"""
import argparse
import hashlib
import http.server
import json
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.parse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'report'))
from render_proof_graph import canonical  # noqa: E402

STALL_AT = 3
NAME = re.compile(r"^theorem\s+([A-Za-z_][\w.']*)")


def node_of(goals):
    return 'g' + hashlib.sha1(canonical('\n\n'.join(goals)).encode()).hexdigest()[:10]


def clean_action(action):
    text = re.sub(r'^```lean\n|\n?```$', '', (action or '').strip())
    return ' '.join(text.split())


class LoopMarker:
    """Annotate demo_episode trace events with graph node ids and loop markers, one attempt at a time."""

    def __init__(self):
        self.node, self.visited, self.tried, self.stall = None, [], set(), 0

    def __call__(self, event):
        kind = event.get('event')
        if kind == 'attempt_start':
            self.node = node_of(event.get('goals') or [])
            self.visited, self.tried, self.stall = [self.node], set(), 0
            event['node'] = self.node
        elif kind == 'step' and self.node is not None:
            pre, action = self.node, clean_action(event.get('action'))
            if event.get('accepted'):
                post = 'qed'
            elif event.get('goals') and event.get('status') not in ('error', 'timeout', 'crash'):
                post = node_of(event['goals'])
            else:
                post = pre
            self.stall = self.stall + 1 if post == pre else 0
            event.update(pre=pre, post=post, action_key=hashlib.sha1((pre + action).encode()).hexdigest()[:10],
                         repeat=(pre, action) in self.tried, revisit=post != pre and post in self.visited,
                         stall=self.stall >= STALL_AT, stall_run=self.stall)
            self.tried.add((pre, action))
            self.visited.append(post)
            self.node = post
        return event


def load_banks(specs):
    questions = []
    for spec in specs:
        name, _, path = spec.partition('=')
        path = Path(path)
        if path.is_dir():
            for file in sorted(path.glob('*.json')):
                p = json.loads(file.read_text())
                questions.append(dict(bank=name, name=p['name'], informal=p['informal'], header=p['header']))
        else:
            for line in path.open():
                p = json.loads(line)
                header = re.sub(r'\s*:=\s*by\s+sorry\s*$', '', p['formal_statement'].strip())
                questions.append(dict(bank=name, name=p['name'], informal=p['natural_language_statement'], header=header))
    kept, seen = [], set()
    for q in questions:  # A name in two banks keeps its first bank, so list the canonical banks first.
        if q['name'] not in seen:
            kept.append(q)
            seen.add(q['name'])
    print(json.dumps(dict(loaded=len(questions), kept=len(kept), repeated_names_skipped=len(questions) - len(kept))), flush=True)
    return kept


def custom_problem(body):
    """A typed statement: one Lean `theorem name ... : goal`, with or without `:= by sorry`, plus optional words."""
    header = re.sub(r'\s*:=\s*(by)?(\s+sorry)?\s*$', '', (body.get('lean') or '').strip())
    found = NAME.match(header)
    if not found or '\n\n' in header or 'sorry' in header:
        raise ValueError('Write one statement, for example: theorem my_q (n : ℕ) (h : Odd n) : Odd (n ^ 2)')
    return dict(name=found.group(1), informal=(body.get('informal') or '').strip() or '(your own statement)', header=header)


def load_presets(path, questions):
    """Sample questions by level. A preset names a bank question, or carries its own header (a new question)."""
    by_name = {q['name']: q for q in questions}
    presets = []
    for p in json.loads(Path(path).read_text())['presets']:
        if 'header' in p:
            if p['name'] not in by_name:
                by_name[p['name']] = dict(bank=p['level'], name=p['name'], informal=p['informal'], header=p['header'])
                questions.append(by_name[p['name']])
        elif p['name'] not in by_name:
            raise SystemExit(f"Preset {p['name']} is in no bank")
        presets.append(dict(by_name[p['name']], level=p['level'], recorded=p.get('recorded', {})))
    return presets


def search(questions, query, limit):
    words = set(re.findall(r'\w+', query.lower()))
    if not words:
        return questions[:limit]
    scored = []
    for q in questions:
        text = (q['informal'] + ' ' + q['name'] + ' ' + q['header']).lower()
        hits = sum(w in text for w in words)
        if hits:
            scored.append((-hits, q['name'], q))
    return [q for _, _, q in sorted(scored, key=lambda s: s[:2])[:limit]]


class Runner:
    """At most one demo_episode child at a time; each run gets a new directory."""

    def __init__(self, args):
        self.args, self.lock, self.child, self.current = args, threading.Lock(), None, None

    def busy(self):
        return self.child is not None and self.child.poll() is None

    def start(self, problem, model_label, samples, seed, horizon):
        with self.lock:
            if self.busy():
                raise RuntimeError('A run is in progress; stop it or wait for it to finish')
            stamp = time.strftime('%Y%m%d-%H%M%S')
            run = f"{stamp}_{model_label}_{problem['name']}"[:120]
            folder = self.args.runs / run
            folder.mkdir(parents=True, exist_ok=False)
            (folder / 'problem.json').write_text(json.dumps(problem, ensure_ascii=False) + '\n')
            meta = dict(run=run, model=model_label, model_path=self.args.models[model_label], samples=samples,
                        seed=seed, horizon=horizon, problem=problem, started=time.time())
            (folder / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n')
            command = [self.args.python, str(self.args.demo_script), '--problem', str(folder / 'problem.json'),
                       '--model', self.args.models[model_label], '--checker', str(self.args.checker),
                       '--environment', str(self.args.environment), '--repl', str(self.args.repl),
                       '--samples', str(samples), '--horizon', str(horizon), '--seed', str(seed),
                       '--output', str(folder / 'out')]
            env = dict(OMP_NUM_THREADS=str(self.args.threads), MKL_NUM_THREADS=str(self.args.threads),
                       PATH='/usr/bin:/bin', HOME=str(Path.home()))
            log = (folder / 'demo.log').open('w')
            self.child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
            self.current = run
            threading.Thread(target=self._finish, args=(self.child, folder, log), daemon=True).start()
            return run

    def _finish(self, child, folder, log):
        code = child.wait()
        log.close()
        (folder / 'EXIT_CODE').write_text(f'{code}\n')

    def check(self, problem, timeout=240):
        """Lean screen of one statement (demo_episode --screen): compiles with sorry? closed by one standard tactic?"""
        with self.lock:
            if self.busy():
                raise RuntimeError('A run is in progress; check the statement when it finishes')
            folder = self.args.runs / 'checks' / f"{time.strftime('%Y%m%d-%H%M%S')}_{problem['name']}"[:120]
            folder.mkdir(parents=True, exist_ok=False)
            (folder / 'problem.json').write_text(json.dumps(problem, ensure_ascii=False) + '\n')
            command = [self.args.python, str(self.args.demo_script), '--problem', str(folder / 'problem.json'), '--screen',
                       '--checker', str(self.args.checker), '--environment', str(self.args.environment),
                       '--repl', str(self.args.repl), '--output', str(folder / 'out')]
            log = (folder / 'check.log').open('w')
            self.child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                          env=dict(PATH='/usr/bin:/bin', HOME=str(Path.home())))
            child, self.current = self.child, None
        try:
            child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            child.kill()
            raise RuntimeError(f'The Lean check took longer than {timeout} s')
        finally:
            log.close()
        summary = folder / 'out' / 'summary.json'
        if not summary.exists():
            return dict(compiles=False, error=(folder / 'check.log').read_text()[-600:])
        return json.loads(summary.read_text())

    def stop(self):
        with self.lock:
            if self.busy():
                self.child.send_signal(signal.SIGINT)  # demo_episode stops after the current attempt and writes its summary.
                return True
            return False


def make_handler(args, questions, recorded, runner, presets, titles):
    order = list(titles)  # Picker order: as listed in the config, then any untitled model.
    keys = sorted(args.models, key=lambda k: order.index(k) if k in order else len(order))
    models = [dict(key=k, **titles.get(k, dict(title=k, group='', detail=''))) for k in keys]
    page = PAGE.replace('__META__', json.dumps(dict(models=models, titles=titles, banks=sorted({q['bank'] for q in questions}),
                                                    questions=len(questions), horizon=args.horizon,
                                                    max_samples=args.max_samples, max_horizon=args.max_horizon), ensure_ascii=False))

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *values):
            sys.stderr.write('%s %s\n' % (time.strftime('%H:%M:%S'), fmt % values))

        def reply(self, code, body, kind='application/json'):
            data = body.encode() if isinstance(body, str) else json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', kind + '; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            url = urllib.parse.urlparse(self.path)
            query = urllib.parse.parse_qs(url.query)
            if url.path == '/':
                return self.reply(200, page, 'text/html')
            if url.path == '/api/search':
                found = search(questions, query.get('q', [''])[0], int(query.get('limit', ['40'])[0]))
                return self.reply(200, [dict(q, recorded=recorded.get(q['name'], {})) for q in found])
            if url.path == '/api/presets':
                return self.reply(200, presets)
            if url.path == '/api/runs':
                runs = []
                for folder in sorted(args.runs.glob('*/meta.json'), reverse=True)[:50]:
                    meta = json.loads(folder.read_text())
                    exit_file = folder.parent / 'EXIT_CODE'
                    runs.append(dict(run=meta['run'], model=meta['model'], name=meta['problem']['name'],
                                     exit=exit_file.read_text().strip() if exit_file.exists() else None))
                return self.reply(200, dict(runs=runs, busy=runner.busy(), current=runner.current))
            if url.path == '/api/events':
                return self.stream(query.get('run', [''])[0])
            return self.reply(404, dict(error='not found'))

        def do_POST(self):
            url = urllib.parse.urlparse(self.path)
            body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0)) or 0) or b'{}')
            if url.path == '/api/stop':
                return self.reply(200, dict(stopped=runner.stop()))
            if url.path == '/api/check':
                try:
                    return self.reply(200, runner.check(custom_problem(body)))
                except (ValueError, RuntimeError) as exc:
                    return self.reply(400, dict(error=str(exc)))
            if url.path != '/api/run':
                return self.reply(404, dict(error='not found'))
            try:
                model = body['model']
                if model not in args.models:
                    raise ValueError(f'unknown model {model!r}')
                samples = int(body.get('samples', 2))
                if not 1 <= samples <= args.max_samples:
                    raise ValueError(f'samples must be 1 to {args.max_samples}')
                if body.get('name'):
                    problem = next((dict(name=q['name'], informal=q['informal'], header=q['header'])
                                    for q in questions if q['name'] == body['name']), None)
                    if problem is None:
                        raise ValueError(f"unknown question {body['name']!r}")
                else:
                    problem = custom_problem(body)
                horizon = int(body.get('horizon', args.horizon))
                if not 1 <= horizon <= args.max_horizon:
                    raise ValueError(f'steps per attempt must be 1 to {args.max_horizon}')
                run = runner.start(problem, model, samples, int(body.get('seed', 20261013)), horizon)
            except (KeyError, ValueError, RuntimeError) as exc:
                return self.reply(400, dict(error=str(exc)))
            return self.reply(200, dict(run=run))

        def stream(self, run):
            folder = args.runs / run
            if not run or '/' in run or not (folder / 'meta.json').exists():
                return self.reply(404, dict(error='unknown run'))
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Cache-Control', 'no-cache')
            self.end_headers()
            trace, marker, offset, last_beat = folder / 'out' / 'trace.jsonl', LoopMarker(), 0, time.monotonic()

            def send(kind, payload):
                self.wfile.write(f'event: {kind}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n'.encode())
                self.wfile.flush()
            try:
                send('meta', json.loads((folder / 'meta.json').read_text()))
                while True:
                    finished = (folder / 'EXIT_CODE').exists()
                    if trace.exists():
                        with trace.open() as handle:
                            handle.seek(offset)
                            while True:
                                line = handle.readline()
                                if not line.endswith('\n'):
                                    break  # A partial line: read it again once the writer finishes it.
                                offset += len(line.encode())
                                send('trace', marker(json.loads(line)))
                    if finished:
                        summary = folder / 'out' / 'summary.json'
                        log = (folder / 'demo.log').read_text()[-3000:]
                        send('end', dict(exit=(folder / 'EXIT_CODE').read_text().strip(),
                                         summary=json.loads(summary.read_text()) if summary.exists() else None,
                                         log_tail=log))
                        return
                    if time.monotonic() - last_beat > 10:
                        self.wfile.write(b': heartbeat\n\n')
                        self.wfile.flush()
                        last_beat = time.monotonic()
                    time.sleep(0.3)
            except (BrokenPipeError, ConnectionResetError):
                return
    return Handler


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>What does the model do in Lean?</title>
<meta name="viewport" content="width=device-width, initial-scale=1"><style>
:root{--ink:#1d1d1b;--ink2:#4a4a46;--muted:#77756f;--rule:#e4e2dc;--paper:#fff;--tint:#f7f6f2;
 --good:#0ca30c;--bad:#d03b3b;--back:#b57a00;--repeat:#6250d6;--accent:#2a78d6}
*{box-sizing:border-box;scrollbar-width:thin;scrollbar-color:#d6d3cb transparent}
::-webkit-scrollbar{width:8px;height:8px}::-webkit-scrollbar-thumb{background:#d6d3cb;border-radius:4px}::-webkit-scrollbar-track{background:transparent}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}html,body{margin:0;height:100%}
body{font:14px/1.5 -apple-system,BlinkMacSystemFont,"Helvetica Neue",Arial,sans-serif;color:var(--ink);background:var(--paper)}
h1,h2,.serif{font-family:"Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif;font-weight:600}
code,pre,.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px}
pre{white-space:pre-wrap;margin:0}
button,select,input,textarea{font:inherit;color:inherit}
a{color:var(--accent)}
.app{display:grid;grid-template-columns:300px 1fr 410px;grid-template-rows:auto 1fr;height:100vh}
header{grid-column:1/-1;display:flex;align-items:center;gap:18px;padding:14px 22px 13px;border-bottom:1px solid var(--rule)}
header h1{font-size:22px;margin:0;letter-spacing:-.005em}
header p{margin:2px 0 0;color:var(--muted);font-size:13px}
#state{margin-left:auto;font-size:13px;color:var(--muted);white-space:nowrap}#state.busy{color:var(--accent);font-weight:600}
#state::before{content:'';display:inline-block;width:8px;height:8px;border-radius:50%;background:#c3c2b7;margin-right:7px;vertical-align:0}
#state.busy::before{background:var(--accent);animation:blink 1.2s ease-in-out infinite}
aside,main,.log{min-height:0;overflow:auto}
aside{border-right:1px solid var(--rule);padding:16px 18px;display:flex;flex-direction:column;overflow:hidden}
h2{font-size:15px;margin:0 0 8px}
h2 .n{color:var(--muted);font-weight:400;margin-right:4px}
.qlist{margin:0 0 6px;padding:0 0 18px;list-style:none;border-top:1px solid var(--rule);flex:1 1 auto;min-height:110px;overflow:auto;-webkit-mask-image:linear-gradient(to bottom,#000 calc(100% - 30px),transparent);mask-image:linear-gradient(to bottom,#000 calc(100% - 30px),transparent)}
.qlist li{padding:7px 0 7px 10px;border-bottom:1px solid var(--rule);cursor:pointer;border-left:2px solid transparent}
.qlist li:hover{background:var(--tint)}.qlist li.on{border-left-color:var(--ink);background:var(--tint)}
.qlist .lv{font-size:12px;font-weight:600;margin-right:6px}
.qlist .tx{display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;font-family:"Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif;font-size:14px;line-height:1.4}
.qlist .lv{font-family:-apple-system,BlinkMacSystemFont,"Helvetica Neue",Arial,sans-serif}
details{margin:4px 0}details summary{cursor:pointer;color:var(--ink2);font-size:13px}
input[type=text],textarea,select{width:100%;padding:6px 8px;border:1px solid #cfccc4;border-radius:3px;background:#fff}
textarea{height:62px;font-family:ui-monospace,Menlo,monospace;font-size:12px;margin-top:6px}
.results{max-height:230px;overflow:auto;margin-top:6px}
.res{padding:6px 2px;border-bottom:1px solid var(--rule);cursor:pointer;font-family:"Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif;font-size:13.5px}.res:hover{background:var(--tint)}
.res .mono{color:var(--muted);font-size:11px;display:block;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.sect{margin-top:18px}
.note{font-size:12.5px;color:var(--muted);margin:4px 0 0}
.chosen{font-family:"Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif;font-size:14px;line-height:1.4;margin:0 0 4px}.chosen b{font-family:-apple-system,BlinkMacSystemFont,"Helvetica Neue",Arial,sans-serif;font-size:13px}.note{font-family:-apple-system,BlinkMacSystemFont,"Helvetica Neue",Arial,sans-serif}.chosen code{display:block;margin-top:3px;color:var(--ink2);font-size:11.5px;word-break:break-word}
.runbox{margin-top:14px;padding-top:12px;border-top:1px solid var(--rule);flex:none}.sect{flex:none}aside>details{flex:none}
.chosen{max-height:118px;overflow:auto}
.btns{display:flex;gap:8px;margin-top:10px}
.run{flex:1;padding:8px;border:1px solid var(--ink);border-radius:3px;background:var(--ink);color:#fff;font-weight:600;cursor:pointer}
.run:disabled{opacity:.35;cursor:default}
.stop{padding:8px 14px;border:1px solid #cfccc4;border-radius:3px;background:#fff;cursor:pointer;color:var(--ink2)}
main{padding:16px 22px;display:flex;flex-direction:column}
.score{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));padding-bottom:12px;border-bottom:1px solid var(--rule)}
.kn{padding:0 12px;border-left:1px solid var(--rule)}.kn:first-child{padding-left:0;border-left:0}
.num{font-family:"Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif;font-size:25px;line-height:1.1;font-variant-numeric:tabular-nums lining-nums;color:var(--ink)}.num b{font-weight:600}.num .of{font-size:15px;color:var(--muted)}
.lab{font-size:12px;color:var(--muted);line-height:1.3;margin-top:3px;white-space:nowrap}.kn{cursor:help}

.fig{flex:1;display:flex;flex-direction:column;min-height:360px;margin-top:10px}
#svg{flex:1;width:100%;min-height:0}
.caption{font-size:12.5px;color:var(--muted);line-height:1.5;margin:6px 0 0;max-width:76ch}
.caption b{color:var(--ink2);font-weight:600}
.sw{display:inline-block;width:18px;height:0;border-top:2px solid;vertical-align:middle;margin:0 2px}
.log{border-left:1px solid var(--rule);padding:16px 18px}
.goal{border-bottom:1px solid var(--rule);padding-bottom:10px;margin-bottom:6px;position:sticky;top:-16px;background:var(--paper);padding-top:16px;margin-top:-16px;z-index:1}
.goal pre{max-height:150px;overflow:auto;color:var(--ink);background:var(--tint);padding:8px 10px;border-radius:3px}
.att{font-family:"Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif;font-weight:600;font-size:15px;margin:18px 0 4px;display:flex;align-items:center;gap:10px}.att::after{content:'';flex:1;border-top:1px solid var(--rule)}
.step{display:grid;grid-template-columns:52px 1fr;column-gap:8px;row-gap:3px;padding:8px 0 8px 8px;border-bottom:1px solid var(--rule);border-left:2px solid transparent;cursor:pointer}
.step.now{border-left-color:var(--accent)}
.step .k{font-size:12px;color:var(--muted);padding-top:1px}
.step .t{font-size:11.5px;color:var(--muted);font-weight:400;font-variant-numeric:tabular-nums}
.step pre.code{max-height:8.4em;overflow:hidden}.step pre.code.open{max-height:none}
.v{font-weight:600}.v.good{color:var(--good)}.v.bad{color:var(--bad)}
.whyline{margin-top:1px;color:var(--muted)}.why{font-style:italic;font-size:12.5px;white-space:nowrap}.why.repeat{color:var(--repeat)}.why.back{color:var(--back)}.why.stuck{color:var(--ink2)}
.err{color:var(--muted);font-size:12px;max-height:3em;overflow:hidden;cursor:zoom-in}.err.open{max-height:none;cursor:zoom-out}
.end{margin:6px 0 2px;font-size:13.5px}.end .good{color:var(--good);font-weight:600}.end .bad{color:var(--bad);font-weight:600}
.fin{color:var(--muted);font-size:12.5px;margin-top:12px}
svg text{font-family:-apple-system,BlinkMacSystemFont,sans-serif;font-size:10.5px;fill:var(--ink2)}
svg .sans{font-family:-apple-system,BlinkMacSystemFont,sans-serif}svg .cap{font-size:11px;fill:var(--muted)}
.node{transition:transform .45s cubic-bezier(.4,0,.2,1),opacity .35s ease}
.edge{transition:d .45s cubic-bezier(.4,0,.2,1),stroke .3s,stroke-width .3s,opacity .3s}
@keyframes drawin{from{stroke-dashoffset:1}to{stroke-dashoffset:0}}.drawin{animation:drawin .55s ease-out forwards}
.halo{opacity:.15;animation:halo 1.8s ease-in-out infinite}@keyframes halo{0%,100%{opacity:.1}50%{opacity:.3}}
@keyframes rise{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}.step,.att,.end,.fin,.pending{animation:rise .35s ease-out}
@keyframes fadein{from{opacity:0}to{opacity:1}}.swap{animation:fadein .3s ease}
@keyframes bump{from{color:var(--accent)}to{color:var(--ink)}}.bump{animation:bump 1.1s ease-out}
.pending{color:var(--muted);font-size:13px;padding:10px 0 10px 10px}
.pending .dot{display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--accent);margin-right:8px;vertical-align:1px;animation:blink 1.2s ease-in-out infinite}
@keyframes blink{0%,100%{opacity:.2}50%{opacity:1}}
.tabs{display:flex;gap:16px;border-bottom:1px solid var(--rule);flex:none}
.tabs button{background:none;border:0;border-bottom:2px solid transparent;margin-bottom:-1px;padding:3px 0 7px;color:var(--muted);cursor:pointer;font-size:13px}
.tabs button.on{color:var(--ink);border-bottom-color:var(--ink);font-weight:600}
.pane{display:none;flex:1 1 auto;min-height:0;flex-direction:column}.pane.on{display:flex}.pane .qlist{border-top:0}
#pane-search .results{max-height:none;flex:1;overflow:auto}
.fl{display:block;font-size:12.5px;color:var(--ink2);margin-top:10px}.fl input,.fl textarea{margin-top:4px}.fl textarea{height:84px}.opt{color:var(--muted)}
.settings{display:grid;grid-template-columns:1fr 1.4fr;gap:10px;font-size:12px;color:var(--muted)}.settings label{display:flex;flex-direction:column;min-width:0}.settings select,.settings input{margin-top:3px;width:100%}
.chk-good{color:var(--good)}.chk-bad{color:var(--bad)}.chk-warn{color:var(--back)}
.log{scroll-behavior:smooth}
@media (prefers-reduced-motion: reduce){*{animation:none!important;transition:none!important;scroll-behavior:auto!important}}
</style></head><body><div class="app">
<header><div><h1>What does the model do in Lean?</h1><p id="hdr"></p></div><span id="state">Idle</span></header>
<aside>
 <h2><span class="n">1</span>Choose a question</h2>
 <div class="tabs"><button data-tab="samples" class="on">Samples</button><button data-tab="search">Search all</button><button data-tab="own">Write your own</button></div>
 <div class="pane on" id="pane-samples"><ul class="qlist" id="presets"></ul></div>
 <div class="pane" id="pane-search"><input type="text" id="q" placeholder="for example: coprime, gcd, odd square" style="margin-top:10px"><div class="results" id="results"></div></div>
 <div class="pane" id="pane-own">
  <label class="fl">In words <span class="opt">(optional; shown with the run)</span><input type="text" id="ownwords" placeholder="If n is odd, then n squared is odd."></label>
  <label class="fl">Lean statement<textarea id="custom" placeholder="theorem my_q (n : ℕ) (h : Odd n) : Odd (n ^ 2)"></textarea></label>
  <div class="btns" style="margin-top:6px"><button class="stop" id="check" style="flex:1">Check it with Lean</button></div>
  <p class="note" id="checkres">Lean checks that the statement is valid, and whether one standard tactic such as simp or omega already proves it. This takes about 20 to 40 seconds.</p>
 </div>
 <div class="sect"><h2><span class="n">2</span>Choose a model</h2><select id="model"></select><p class="note" id="mdetail"></p></div>
 <details class="sect"><summary>Recorded runs (replay)</summary><div id="runs" class="results"></div>
  <label class="note" style="display:block">Replay speed <input id="delay" type="range" min="0" max="3000" value="900" style="width:100%"></label></details>
 <div class="runbox"><h2><span class="n">3</span>Run</h2>
  <p class="chosen" id="chosen">No question chosen yet.</p>
  <div class="settings"><label>Attempts<select id="samples"></select></label><label>Steps per attempt<select id="horizon"></select></label></div>
  <details style="margin-top:4px"><summary class="note">Seed</summary><input type="text" id="seed" value="20261013" style="margin-top:4px;width:120px"> <span class="note">Same seed, same sampling.</span></details>
  <p class="note" id="hwarn" style="display:none;color:var(--back)">The recorded evaluations used 6 steps per attempt, so results with another number are not comparable to them.</p>
  <div class="btns"><button class="run" id="run">Run it live</button><button class="stop" id="stop">Stop</button><button class="stop" id="clear" title="Clear the graph and the record">Clear</button></div></div>
</aside>
<main>
 <div class="score" id="stats"></div>
 <div class="fig"><svg id="svg"></svg>
 <p class="caption"><b>How to read the graph.</b> Each circle is a proof state, numbered in the order the model first reached it; hover over one to see its Lean goal.
 A grey line is a tactic Lean accepted, thicker when several attempts took it; the <span class="sw" style="border-color:#4a4a46"></span> dark line is the current attempt and the
 <span class="sw" style="border-color:#2a78d6"></span> blue arrow the latest step. A <b style="color:#d03b3b">red number</b> counts tactics Lean rejected at that state, ringed in <b style="color:#6250d6">violet</b> if the model tried the same one again.
 <span class="sw" style="border-color:#eda100;border-top-style:dashed"></span> Dashed lines go back to an earlier state. <b style="color:#0ca30c">Green</b> marks a finished proof.</p></div>
</main>
<div class="log"><div class="goal"><h2 id="goallabel" style="font-size:14px;margin-bottom:4px">Goal now</h2><pre id="goal">No run yet.</pre></div><div id="turns"></div></div>
</div>
<script>
const META=__META__;
const $=id=>document.getElementById(id);
const esc=s=>String(s??'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
const LEVEL={easy:'#0a7d0a',medium:'#9a6400',hard:'#b22f2f',new:'#2462b0'};
const TITLE=k=>(META.titles[k]||{}).title||k;
$('hdr').textContent=`Our own 0.5B Qwen provers, running on cpu-angad. Each tactic the model writes goes to Lean, and Lean's answer goes back to the model.`;
const groups={};META.models.forEach(m=>{const g=m.group||'Models';if(!groups[g]){groups[g]=document.createElement('optgroup');groups[g].label=g;$('model').append(groups[g]);}groups[g].append(new Option(m.title,m.key));});
const showDetail=()=>{const m=META.models.find(x=>x.key===$('model').value);$('mdetail').textContent=m?`${m.detail}${m.letter?` (model ${m.letter} in our records)`:''}`:'';};
$('model').onchange=showDetail;$('model').value=META.models.some(m=>m.key==='C_final')?'C_final':META.models[0].key;showDetail();
for(let i=1;i<=META.max_samples;i++)$('samples').add(new Option(i,i));$('samples').value=Math.min(2,META.max_samples);
[4,6,8,10,12].filter(h=>h<=META.max_horizon).forEach(h=>$('horizon').add(new Option(h===META.horizon?`${h} (as evaluated)`:`${h}`,h)));$('horizon').value=META.horizon;
$('horizon').onchange=()=>{$('hwarn').style.display=+$('horizon').value===META.horizon?'none':'block';};
let tab='samples';
function ownPreview(){const w=$('ownwords').value.trim(),l=$('custom').value.trim();$('chosen').innerHTML=l?`${esc(w||'Your own statement')}<code>${esc(l)}</code>`:'Write a Lean statement in section 1.';}
document.querySelectorAll('.tabs button').forEach(b=>b.onclick=()=>{tab=b.dataset.tab;document.querySelectorAll('.tabs button').forEach(x=>x.classList.toggle('on',x===b));
 document.querySelectorAll('.pane').forEach(p=>p.classList.toggle('on',p.id==='pane-'+tab));
 if(tab==='own')ownPreview();else if(chosen)choose(chosen,document.querySelector('.qlist li.on'));else $('chosen').textContent='No question chosen yet.';if(tab==='search')$('q').focus();});
let chosen=null;
function recLine(rec){const parts=Object.entries(rec||{}).map(([m,[k,n]])=>`${TITLE(m)}: ${k} of ${n}`);return parts.length?`<div class="note">In our recorded runs: ${esc(parts.join('; '))}.</div>`:'';}
function choose(q,el){chosen=q;document.querySelectorAll('.qlist li').forEach(b=>b.classList.remove('on'));if(el)el.classList.add('on');
 $('chosen').innerHTML=`${esc(q.informal)}<code>${esc(q.header)}</code>${recLine(q.recorded)}`;}
const LVLNAME={easy:'Easy',medium:'Medium',hard:'Hard',new:'New'};
fetch('/api/presets').then(r=>r.json()).then(ps=>ps.forEach(p=>{const li=document.createElement('li');
 li.innerHTML=`<span class="tx"><span class="lv" style="color:${LEVEL[p.level]||'#555'}">${LVLNAME[p.level]||esc(p.level)}</span>${esc(p.informal)}</span>`;li.title=p.header;li.onclick=()=>choose(p,li);$('presets').append(li);}));
async function find(){const r=await fetch('/api/search?q='+encodeURIComponent($('q').value));const rows=await r.json();$('results').innerHTML='';
 rows.forEach(q=>{const d=document.createElement('div');d.className='res';d.innerHTML=`${esc(q.informal)}<span class="mono">${esc(q.header)}</span>`;d.onclick=()=>choose(q,null);$('results').append(d);});}
let t;$('q').oninput=()=>{clearTimeout(t);t=setTimeout(find,250)};find();
$('custom').oninput=$('ownwords').oninput=()=>{ownPreview();$('checkres').className='note';$('checkres').textContent='Not checked yet. Check it with Lean, or run it directly.';};
function readingWarnings(header,goal){const out=[];
 if(goal.includes('↑')&&!header.includes('↑'))out.push('Lean inserted a type conversion (shown as ↑). Check that the types are the ones you meant.');
 const declared=new Set();for(const m of header.matchAll(/[({\[]([^:(){}\[\]]+):/g))m[1].trim().split(/\s+/).forEach(v=>declared.add(v));
 goal.split('\n').forEach(line=>{const m=line.match(/^([^:⊢]+?) : /);if(!m)return;
  m[1].trim().split(/\s+/).forEach(v=>{if(!declared.has(v))out.push(`Lean treats "${v}" as a new variable, because the statement never declares it. If you meant a known name, check the spelling.`);});});
 return [...new Set(out)];}
$('check').onclick=async()=>{const lean=$('custom').value.trim();if(!lean){alert('Write a Lean statement first.');return;}
 const btn=$('check'),res=$('checkres'),t0=Date.now();btn.disabled=true;res.className='note';const tick=setInterval(()=>res.textContent=`Checking with Lean · ${Math.round((Date.now()-t0)/1000)} s`,500);
 try{const r=await fetch('/api/check',{method:'POST',body:JSON.stringify({lean,informal:$('ownwords').value})});const j=await r.json();
  if(!r.ok){res.className='note chk-bad';res.textContent=j.error;}
  else if(!j.compiles){res.className='note chk-bad';res.textContent='Lean does not accept this statement. '+String(j.error||'').split('\n').slice(0,3).join(' ').slice(0,300);}
  else{const goal=(j.goals||[]).join('\n\n'),warn=readingWarnings(lean,goal);
   const head=j.trivial?`<span class="chk-warn">Valid, but one standard tactic already proves it (${esc((j.solved_by||[]).join(', '))}). A run will show little.</span>`
    :'<span class="chk-good">Valid, and no single standard tactic proves it. Ready to run.</span>';
   res.className='note';res.innerHTML=head+(goal?`<br>Lean reads it as:<pre class="mono" style="background:var(--tint);padding:6px 8px;margin-top:4px;border-radius:3px;color:var(--ink)">${esc(goal)}</pre>`:'')
    +warn.map(w=>`<div class="chk-warn" style="margin-top:4px">${esc(w)}</div>`).join('');}}
 catch(e){res.className='note chk-bad';res.textContent='The check failed: '+e;}finally{clearInterval(tick);btn.disabled=false;runs();}};
async function runs(){const r=await (await fetch('/api/runs')).json();$('state').textContent=r.busy?'Running on cpu-angad…':'Idle';$('state').className=r.busy?'busy':'';$('run').disabled=r.busy;
 $('runs').innerHTML='';r.runs.forEach(x=>{const d=document.createElement('div');d.className='res';const when=x.run.slice(9,11)+':'+x.run.slice(11,13);
  d.innerHTML=`${esc(x.name)}<span class="mono">${esc(TITLE(x.model))} · ${when} · ${x.exit===null?'still running':x.exit==='0'?'finished':'stopped'}</span>`;d.onclick=()=>watch(x.run,true);$('runs').append(d);});}
runs();setInterval(runs,5000);
$('run').onclick=async()=>{const body={model:$('model').value,samples:+$('samples').value,seed:+$('seed').value,horizon:+$('horizon').value};
 if(tab==='own'){if(!$('custom').value.trim()){alert('Write a Lean statement first.');return;}body.lean=$('custom').value;body.informal=$('ownwords').value;}
 else if(chosen)body.name=chosen.name;else{alert('Choose a question first.');return;}
 const r=await fetch('/api/run',{method:'POST',body:JSON.stringify(body)});const j=await r.json();if(!r.ok){alert(j.error);return;}runs();watch(j.run,false);};
$('stop').onclick=async()=>{await fetch('/api/stop',{method:'POST'});runs();};
$('clear').onclick=()=>{if(src)src.close();src=null;clearTimeout(timer);timer=null;queue=[];reset();history.replaceState(null,'',location.pathname);};
let G,src=null,queue=[],timer=null,replay=false,goalsOf={};
function reset(){G={nodes:{},order:[],edges:[],attempt:0,proved:0,ended:0,steps:0,rejected:0,repeats:0,revisits:0,maxStall:0,leafCount:{},cur:-1,root:null,node:null,samples:0,prev:null};
 unpend();goalsOf={};$('turns').innerHTML='';$('goal').textContent='No run yet.';$('goallabel').textContent='Goal now';draw();stats();}
let pend=null,pendTimer=0;
function unpend(){if(pend){pend.remove();pend=null;}clearInterval(pendTimer);}
function pending(text){unpend();if(replay)return;const d=document.createElement('div');d.className='pending';const t0=Date.now();
 const upd=()=>{d.innerHTML=`<span class="dot"></span>${esc(text)} · ${Math.round((Date.now()-t0)/1000)} s`;};upd();pendTimer=setInterval(upd,1000);
 $('turns').append(d);d.scrollIntoView({block:'nearest',behavior:'smooth'});pend=d;}
function setGoal(text){const g=$('goal');if(g.textContent===text)return;g.classList.remove('swap');void g.offsetWidth;g.textContent=text;g.classList.add('swap');}
function addNode(id,kind,label){if(!G.nodes[id]){G.nodes[id]={id,kind,label,stall:false};G.order.push(id);}return G.nodes[id];}
function watch(run,isReplay){if(src)src.close();clearTimeout(timer);timer=null;reset();replay=isReplay;queue=[];setGoal(isReplay?'Loading the recorded run.':'Loading the model and starting Lean (about 10 seconds).');pending('Loading the model and starting Lean');
 src=new EventSource('/api/events?run='+encodeURIComponent(run));
 src.addEventListener('meta',e=>{const m=JSON.parse(e.data);G.samples=m.samples||0;G.horizon=m.horizon;$('chosen').innerHTML=`<b>${esc(TITLE(m.model))}</b> on: ${esc(m.problem.informal)}<code>${esc(m.problem.header)}</code>`;});
 src.addEventListener('trace',e=>{queue.push(JSON.parse(e.data));pump();});
 src.addEventListener('end',e=>{queue.push({event:'end',...JSON.parse(e.data)});pump();src.close();});}
function pump(){if(timer)return;const delay=replay?+$('delay').value:0;const next=()=>{const ev=queue.shift();if(!ev){timer=null;return;}apply(ev);timer=setTimeout(next,ev.event==='step'?delay:ev.event==='attempt_end'?delay*.6:0);};timer=setTimeout(next,0);}
function add(html,cls,i){const d=document.createElement('div');d.className=cls;d.innerHTML=html;if(i!==undefined){d.dataset.i=i;d.onclick=()=>{G.cur=i;draw();mark();};}
 d.querySelectorAll('.err,pre.code').forEach(x=>x.onclick=ev=>{ev.stopPropagation();x.classList.toggle('open');});$('turns').append(d);d.scrollIntoView({block:'nearest',behavior:'smooth'});return d;}
function mark(){document.querySelectorAll('.step').forEach(m=>m.classList.toggle('now',+m.dataset.i===G.cur));}
const VERDICT={changed:'Accepted. The goal changed.',rejected:'Rejected. The goal did not change.',format_error:'Rejected: not readable as Lean tactics.',
 forbidden_construct:'Rejected: uses a forbidden command, such as sorry.',repeated_state:'Rejected: it led back to a goal already seen.',no_progress:'Ran, but the goal did not change.',
 timeout:'Lean timed out on this tactic.',crash:'Lean crashed on this tactic.',error:'Lean failed on this step.'};
function verdict(ev){if(ev.accepted)return['Accepted. The whole proof checks.','good'];
 if(ev.status==='partial'){const n=ev.tactics_applied||0;return[n===1?'The first tactic was accepted, then an error.':`The first ${n} tactics were accepted, then an error.`,''];}
 return[VERDICT[ev.status]||`Rejected (${String(ev.status).replace(/_/g,' ')}).`,ev.status==='changed'?'':'bad'];}
function apply(ev){unpend();
 if(ev.event==='attempt_start'){G.attempt=ev.sample+1;const label=(ev.goals||[]).join('\n\n');addNode(ev.node,'goal',label);goalsOf[ev.node]=label;if(!G.root)G.root=ev.node;G.node=ev.node;
  setGoal(label);add(`Attempt ${G.attempt}`,'att');pending('The model is writing step 1, then Lean checks it');}
 else if(ev.event==='step'){G.steps++;const pre=ev.pre;let dst=ev.post;
  if(ev.accepted)addNode('qed','qed','Proof complete');
  else if(dst===pre){dst='x'+ev.action_key;addNode(dst,'fail',ev.status);G.leafCount[dst]=(G.leafCount[dst]||0)+1;}
  else{const label=(ev.goals||[]).join('\n\n');addNode(dst,'goal',label);goalsOf[dst]=label;}
  if(!ev.accepted&&!['changed','partial'].includes(ev.status))G.rejected++;if(ev.repeat)G.repeats++;if(ev.revisit)G.revisits++;G.maxStall=Math.max(G.maxStall,ev.stall_run||0);
  Object.values(G.nodes).forEach(n=>n.stall=false);if(ev.stall&&G.nodes[pre])G.nodes[pre].stall=true;G.node=dst.startsWith('x')?pre:dst;
  G.edges.push({src:pre,dst,ev});G.cur=G.edges.length-1;
  const action=(ev.action||'').replace(/^```lean\n|\n?```\s*$/g,'').trim()||'(the model wrote nothing usable)';
  const [vt,vc]=verdict(ev);
  const notes=[ev.repeat&&'<span class="why repeat">same tactic again at this goal</span>',ev.revisit&&'<span class="why back">back at an earlier goal</span>',
   ev.harness_backtrack&&'<span class="why back">step undone after 2 failed tactics here</span>',ev.stall&&`<span class="why stuck">stuck for ${ev.stall_run} steps</span>`].filter(Boolean);
  const why=notes.length?`<div class="whyline">${notes.join(' · ')}</div>`:'';
  add(`<span class="k">Step ${ev.step+1}</span><span class="t">model ${(+ev.generated_seconds||0).toFixed(1)} s, Lean ${(+ev.lean_seconds||0).toFixed(1)} s</span>
   <span class="k">Model</span><pre class="code">${esc(action)}</pre>
   <span class="k">Lean</span><div><span class="v ${vc}">${esc(vt)}</span>${why}${ev.error?`<pre class="err">${esc(ev.error)}</pre>`:''}</div>`,'step',G.cur);
  mark();setGoal(ev.accepted?'No goals left. The proof is complete.':(goalsOf[G.node]||$('goal').textContent));
  if(!ev.done)pending(`The model is writing step ${ev.step+2}, then Lean checks it`);}
 else if(ev.event==='attempt_end'){G.ended++;if(ev.outcome==='proved')G.proved++;
  const why={not_proved:`not proved within ${G.horizon||META.horizon} steps`,prompt_cap:'stopped: the prompt grew too long',error:'stopped by an error',timeout:'stopped: Lean timed out',crash:'stopped: Lean crashed'}[ev.outcome]||ev.outcome.replace(/_/g,' ');
  add(ev.outcome==='proved'?`Attempt ${ev.sample+1}: <span class="good">proved</span>.`:`Attempt ${ev.sample+1}: <span class="bad">${esc(why)}</span>.`,'end');
  if(G.samples&&G.ended<G.samples)pending(`Starting attempt ${G.ended+1} of ${G.samples}`);}
 else if(ev.event==='end'){add(ev.summary?`Run finished. ${esc(ev.summary.accepted)} of ${esc(ev.summary.attempts)} attempts proved the theorem.`:`Run ended with exit code ${esc(ev.exit)}.`,'fin');
  if(ev.exit!=='0'&&!ev.summary)add(`<pre class="err open">${esc(ev.log_tail)}</pre>`,'fin');runs();}
 stats();draw();$('goallabel').textContent='Goal now'+(G.node&&G.node!=='qed'&&G.nodes[G.node]?` (proof state ${stateNo(G.node)})`:'');}
function stats(){const now={proved:G.proved,ended:G.ended,steps:G.steps,rejected:G.rejected,repeats:G.repeats,revisits:G.revisits,maxStall:G.maxStall},prev=G.prev;
 const b=k=>`<b${prev&&prev[k]!==now[k]?' class="bump"':''}>${now[k]}</b>`;G.prev=now;
 const cell=(v,l,tip)=>`<div class="kn" title="${tip}"><div class="num">${v}</div><div class="lab">${l}</div></div>`;
 $('stats').innerHTML=cell(G.ended?`${b('proved')}<span class="of"> of </span>${b('ended')}`:'<b>–</b>','proved','Attempts that ended with a complete proof Lean accepts, out of the attempts finished so far')
  +cell(b('steps'),'steps','Tactics the model has sent to Lean in this run')
  +cell(b('rejected'),'rejected','Steps where Lean rejected the tactic or the goal did not change')
  +cell(b('repeats'),'repeats','Steps where the model sent a tactic it had already tried at the same goal')
  +cell(b('revisits'),'went back','Steps that returned to a goal the attempt had already reached')
  +cell(b('maxStall'),'most stuck','The longest run of consecutive steps with no change to the goal');}
const NS='http://www.w3.org/2000/svg',mk=(t,a)=>{const el=document.createElementNS(NS,t);for(const k in a)el.setAttribute(k,a[k]);return el};
function stateNo(id){return G.order.filter(x=>!x.startsWith('x')&&x!=='qed').indexOf(id)+1;}
const REDUCED=matchMedia('(prefers-reduced-motion: reduce)').matches;
let V=null,vbAnim=0;
function setView(W,H){const svg=$('svg'),to=[0,0,W,H];
 if(!V||REDUCED){V=to;svg.setAttribute('viewBox',to.join(' '));return;}
 const from=V.slice(),t0=performance.now(),dur=450;cancelAnimationFrame(vbAnim);
 const tick=now=>{const p=Math.min(1,(now-t0)/dur),e=p<.5?2*p*p:1-Math.pow(-2*p+2,2)/2;V=from.map((v,i)=>v+(to[i]-v)*e);svg.setAttribute('viewBox',V.join(' '));if(p<1)vbAnim=requestAnimationFrame(tick);};
 vbAnim=requestAnimationFrame(tick);}
function initSvg(){const svg=$('svg');svg.innerHTML='';V=null;svg.setAttribute('preserveAspectRatio','xMidYMin meet');
 const defs=mk('defs',{});defs.innerHTML='<marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0L10,5L0,10z" fill="#2a78d6"/></marker>';
 svg.append(defs,mk('g',{id:'gE'}),mk('g',{id:'gN'}));G.el={n:{},e:{}};}
const firstLine=a=>(a||'').replace(/^```lean\n|\n?```\s*$/g,'').split('\n')[0];
function draw(){const svg=$('svg');if(!G.el)initSvg();
 if(!G.order.length){if(!$('gEmpty')){const t=mk('text',{id:'gEmpty',x:'50%',y:'50%','text-anchor':'middle',class:'sans',style:'font-size:13px;fill:#898781'});
   t.textContent='Choose a question and a model, then press Run it live.';svg.append(t);}svg.removeAttribute('viewBox');V=null;return;}
 if($('gEmpty'))$('gEmpty').remove();
 // States (goal and proof-complete nodes), rejected steps per state, and moves between states.
 const states=G.order.filter(id=>!id.startsWith('x')),num={};states.filter(id=>id!=='qed').forEach((id,i)=>num[id]=i+1);
 const fails={},repeat={},moves={},firstIn={};
 G.edges.forEach((e,i)=>{if(e.dst.startsWith('x')){(fails[e.src]=fails[e.src]||[]).push(e);if(e.ev.repeat)repeat[e.src]=true;return;}
  const k=e.src+'>'+e.dst,m=moves[k]=moves[k]||{src:e.src,dst:e.dst,n:0,acc:false,hb:false,steps:[]};
  m.n++;m.acc=m.acc||e.ev.accepted;m.hb=m.hb||!!e.ev.harness_backtrack;m.steps.push(i);
  if(!(e.dst in firstIn)&&e.dst!==G.root&&e.dst!=='qed')firstIn[e.dst]=e.src;});  // a first arrival is never a revisit
 // Tree layout: each state sits under the state it was first reached from; proof complete gets its own bottom row.
 const kids={};states.forEach(id=>{const p=firstIn[id];if(p!==undefined)(kids[p]=kids[p]||[]).push(id);});
 const width={},span=id=>width[id]??(width[id]=Math.max(1,(kids[id]||[]).reduce((s,c)=>s+span(c),0)));
 const at={},place=(id,x0,d)=>{at[id]=[x0+span(id)/2,d];let x=x0;(kids[id]||[]).forEach(c=>{place(c,x,d+1);x+=span(c);});};
 place(G.root,0,0);let extra=span(G.root);states.forEach(id=>{if(!at[id]&&id!=='qed'){place(id,extra,1);extra+=span(id);}});
 if(G.nodes.qed){const ps=Object.values(moves).filter(m=>m.dst==='qed').map(m=>at[m.src]).filter(Boolean);at.qed=[ps.reduce((a,p)=>a+p[0],0)/ps.length,Math.max(...ps.map(p=>p[1]))+1];}
 const UX=92,UY=86,PAD=46,cols=extra,rows=Math.max(...Object.values(at).map(p=>p[1]))+1;
 const W=Math.max(cols*UX,440)+2*PAD,H=Math.max(rows*UY,250)+PAD,off=(W-cols*UX)/2,pos={};
 Object.entries(at).forEach(([id,[c,d]])=>pos[id]=[off+c*UX,PAD+d*UY]);
 setView(W,H);
 const cur=G.edges[G.cur],curSample=cur?cur.ev.sample:null,onPath=new Set();
 G.edges.forEach((e,i)=>{if(i<=G.cur&&e.ev.sample===curSample&&!e.dst.startsWith('x'))onPath.add(e.src+'>'+e.dst);});
 const R=14;
 Object.values(moves).forEach(m=>{const [x1,y1]=pos[m.src],[x2,y2]=pos[m.dst],k=m.src+'>'+m.dst;
  const isCur=cur&&!cur.dst.startsWith('x')&&cur.src===m.src&&cur.dst===m.dst;
  const up=y2<y1,same=y2===y1,skip=y2-y1>UY*1.05,backward=up||(m.hb&&!(y2>y1));
  let d;if(y2>y1&&!skip){const ym=(y1+y2)/2;d=`M${x1},${y1+R}C${x1},${ym} ${x2},${ym} ${x2},${y2-R}`;}
  else if(skip){const side=x2>x1?1:-1;d=`M${x1},${y1+R}C${x1+side*80},${y1+UY*.6} ${x2+side*80},${y2-UY*.6} ${x2},${y2-R}`;}
  else if(same){d=`M${x1},${y1-R}C${x1},${y1-UY*.55} ${x2},${y2-UY*.55} ${x2},${y2-R}`;}
  else{const side=x2>=x1?1:-1,bx=(side>0?Math.max(x1,x2):Math.min(x1,x2))+side*58;d=`M${x1+side*R},${y1}C${bx},${y1} ${bx},${y2} ${x2+side*R},${y2}`;}
  const stroke=isCur?'#2a78d6':m.acc?'#0ca30c':backward?'#eda100':onPath.has(k)?'#4a4a46':'#c3c2b7';
  let p=G.el.e[k];const fresh=!p;
  if(fresh){p=mk('path',{class:'edge',fill:'none','stroke-linecap':'round'});p.append(mk('title',{}));backward?$('gE').prepend(p):$('gE').append(p);G.el.e[k]=p;}
  p.setAttribute('d',d);p.style.d=`path("${d}")`;p.setAttribute('stroke',stroke);
  p.setAttribute('stroke-width',isCur?3:backward?1.2:Math.min(1.4+0.9*(m.n-1),5));p.setAttribute('opacity',isCur?1:backward?.55:1);
  if(isCur)p.setAttribute('marker-end','url(#arr)');else p.removeAttribute('marker-end');
  p.firstChild.textContent=`${m.n} step${m.n>1?'s':''}: `+firstLine(G.edges[m.steps[m.steps.length-1]].ev.action);
  if(fresh&&!REDUCED&&!backward){p.setAttribute('pathLength','1');p.style.strokeDasharray='1';p.classList.add('drawin');
   p.addEventListener('animationend',()=>{p.classList.remove('drawin');p.removeAttribute('pathLength');p.style.strokeDasharray='';},{once:true});}
  else if(!p.classList.contains('drawin'))p.style.strokeDasharray=backward?'5 4':'';});
 states.forEach(id=>{const n=G.nodes[id],[x,y]=pos[id];let g=G.el.n[id];
  if(!g){g=mk('g',{class:'node'});$('gN').append(g);G.el.n[id]=g;
   const from=(firstIn[id]&&pos[firstIn[id]])||(id==='qed'&&cur&&pos[cur.src])||[x,y];
   g.style.transform=`translate(${from[0]}px,${from[1]}px)`;g.style.opacity=REDUCED?1:0;getComputedStyle(g).transform;}
  g.style.transform=`translate(${x}px,${y}px)`;g.style.opacity=1;g.innerHTML='';
  const isNow=id===G.node;
  if(n.stall)g.append(mk('circle',{r:R+7,fill:'none',stroke:'#898781','stroke-width':1.6,'stroke-dasharray':'3 3'}));
  if(n.kind==='qed'){g.append(mk('circle',{r:R+2,fill:'#0ca30c'}));g.append(mk('path',{d:'M-6,0l4,4l8,-8',fill:'none',stroke:'#fff','stroke-width':2.4,'stroke-linecap':'round','stroke-linejoin':'round'}));
   const t=mk('text',{y:R+16,'text-anchor':'middle',class:'sans cap',style:'fill:#0ca30c;font-weight:600'});t.textContent='proved';g.append(t);}
  else{if(isNow)g.append(mk('circle',{r:R+5,fill:'#2a78d6',class:'halo'}));
   g.append(mk('circle',{r:R,fill:isNow?'#2a78d6':'#fff',stroke:isNow?'#2a78d6':'#4a4a46','stroke-width':1.5}));
   const t=mk('text',{y:4,'text-anchor':'middle',class:'sans',style:`font-size:11px;font-weight:600;fill:${isNow?'#fff':'#4a4a46'}`});t.textContent=num[id];g.append(t);
   if(id===G.root){const c=mk('text',{y:-R-8,'text-anchor':'middle',class:'sans cap'});c.textContent='start';g.append(c);}}
  const tt=mk('title',{});tt.textContent=n.kind==='qed'?'Proof complete':`Proof state ${num[id]}\n${n.label}`;g.append(tt);
  const f=fails[id];if(f){const bx=R+2,by=-R+1,curHere=cur&&cur.src===id&&cur.dst.startsWith('x'),bg=mk('g',{});
   if(curHere)bg.append(mk('circle',{cx:bx,cy:by,r:12,fill:'none',stroke:'#2a78d6','stroke-width':2.2}));
   bg.append(mk('circle',{cx:bx,cy:by,r:8.5,fill:'#d03b3b',stroke:repeat[id]?'#6250d6':'#fff','stroke-width':repeat[id]?2.4:1.5}));
   const c=mk('text',{x:bx,y:by+3.6,'text-anchor':'middle',class:'sans',style:'font-size:10px;font-weight:700;fill:#fff'});c.textContent=f.length;bg.append(c);
   const bt=mk('title',{});bt.textContent=`Lean rejected ${f.length} tactic${f.length>1?'s':''} at proof state ${num[id]}${repeat[id]?' (the model tried one of them again)':''}\n`
    +f.map(e=>'• '+firstLine(e.ev.action).slice(0,70)+'  →  '+(e.ev.error||e.ev.status).split('\n')[0].slice(0,70)).join('\n');bg.append(bt);g.append(bg);}});}
reset();
const hashRun=decodeURIComponent((location.hash.match(/replay=([^&]+)/)||[])[1]||'');
if(hashRun){$('delay').value=(location.hash.match(/delay=(\d+)/)||[])[1]||900;watch(hashRun,true);}
</script></body></html>"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', action='append', required=True, help='LABEL=PATH, repeatable; our checkpoints only')
    parser.add_argument('--bank', action='append', required=True, help='NAME=pool.jsonl or NAME=problems_dir, repeatable')
    parser.add_argument('--recorded', type=Path, help='eval_by_model.json: recorded k/n per question and model')
    parser.add_argument('--presets', type=Path, help='configs/eval/live_demo_presets.json: sample questions by level')
    for name in ('checker', 'environment', 'repl', 'runs'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--demo-script', type=Path, default=Path(__file__).resolve().parent / 'demo_episode.py')
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--threads', type=int, default=8, help='CPU threads for the model in each run')
    parser.add_argument('--horizon', type=int, default=6, help='Actions per attempt; 6 matches the evaluations')
    parser.add_argument('--max-samples', type=int, default=16)
    parser.add_argument('--max-horizon', type=int, default=12, help='Largest choosable number of actions per attempt')
    args = parser.parse_args(argv)
    args.models = dict(spec.split('=', 1) for spec in args.model)
    questions = load_banks(args.bank)
    presets = load_presets(args.presets, questions) if args.presets else []
    titles = json.loads(args.presets.read_text()).get('models', {}) if args.presets else {}
    recorded = {}
    if args.recorded:
        for bank in json.loads(args.recorded.read_text()).values():
            for model, per in bank.items():
                for name, kn in per.items():
                    recorded.setdefault(name.split(':')[0], {})[model.split(' ')[0]] = kn
    args.runs.mkdir(parents=True, exist_ok=True)
    runner = Runner(args)
    server = http.server.ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(args, questions, recorded, runner, presets, titles))
    print(json.dumps(dict(listening=f'127.0.0.1:{args.port}', questions=len(questions), models=list(args.models),
                          runs=str(args.runs))), flush=True)
    try:
        server.serve_forever()
    finally:
        runner.stop()


if __name__ == '__main__':
    main()
