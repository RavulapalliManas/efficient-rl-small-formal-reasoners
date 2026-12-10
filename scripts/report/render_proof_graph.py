"""Render recorded Lean episodes of one theorem as an animated HTML page: model action, Lean reply, state graph.

Input: a run_tactic_rl.py rollouts.jsonl (step lines carry `state` and `tactic`) or a demo_episode.py
trace.jsonl (step events carry `observation` and `action`). --task selects one theorem by task_id or
problem name. Every attempt on it becomes a path; identical goal states merge into one node, so the
graph shows where attempts agree, branch, fail and backtrack. A step that leaves the goal unchanged
ends in a red leaf; an accepted proof ends in the QED node. The page replays the steps in record
order, one attempt after another. It shows recorded behaviour only: no model and no Lean run here.
k/n for the theorem and for the whole input file are counted from the file and printed on the page.
Peak: one parsed line at a time plus the selected theorem's steps; well under 100 MB.
"""
import argparse
from collections import defaultdict
import hashlib
import html
import json
from pathlib import Path
import re
import textwrap

GOAL = re.compile(r'/- tactic state:\n(.*?)\n\s*-/', re.S)
PROGRESS = ('changed', 'partial')


def goal_text(record):
    if record.get('goals') is not None:
        goals = record['goals']
        return '\n\n'.join(goals) if isinstance(goals, list) else str(goals)
    match = GOAL.search(record.get('observation') or record.get('state') or '')
    return textwrap.dedent(match.group(1)).strip() if match else '(goal not recorded)'


def is_step(record):
    return ('tactic' in record or 'action' in record) and 'step' in record and record.get('event', 'step') == 'step'


def load(path, task):
    """Return the selected theorem's attempts, its header line, and file-level counts."""
    attempts, outcome = defaultdict(list), defaultdict(bool)
    header = None
    with open(path) as handle:
        for line in handle:
            record = json.loads(line)
            if not is_step(record):
                continue
            name = str(record.get('task_id') or record.get('problem'))
            key = (name, record.get('group'), record.get('sample'), record.get('visit'))
            outcome[key] |= bool(record.get('accepted'))
            if task not in name or record.get('automation'):
                continue
            if header is None:
                found = re.search(r'```lean\n(.*?:= by)', record.get('observation') or record.get('state') or '', re.S)
                header = ' '.join(found.group(1).split()) if found else name
            attempts[key].append(dict(
                step=record['step'], goal=goal_text(record),
                action=re.sub(r'^```lean\n|\n?```$', '', (record.get('action') or record.get('tactic') or '').strip()),
                status=record.get('status'), error=' '.join(str(record.get('error') or '').split())[:400],
                backtrack=bool(record.get('harness_backtrack')), accepted=bool(record.get('accepted')),
                applied=record.get('tactics_applied', 0)))
    theorems = defaultdict(list)
    for key, accepted in outcome.items():
        theorems[key[0]].append(accepted)
    counts = dict(file_attempts=len(outcome), file_accepted=sum(outcome.values()), file_theorems=len(theorems),
                  file_solved=sum(any(v) for v in theorems.values()))
    return [sorted(steps, key=lambda s: s['step']) for _, steps in sorted(attempts.items(), key=lambda kv: str(kv[0]))], header, counts


def canonical(goal):
    """Rename context variables in order of declaration, so states equal up to renaming share a node."""
    names = []
    for line in goal.splitlines():
        found = re.match(r"^\s*([^\s:⊢][^:⊢]*?) : ", line)
        if found:
            names += [n for n in found.group(1).split() if n not in names]
    for i, name in enumerate(names):
        goal = re.sub(r"(?<![\w.'])" + re.escape(name) + r"(?![\w'])", f'v{i}', goal)
    return goal


def node_id(goal):
    return 'g' + hashlib.sha1(canonical(goal).encode()).hexdigest()[:10]


def build(attempts):
    """Nodes are goal states; each step adds one edge from its goal to the next recorded goal."""
    nodes, events = {}, []
    for a, steps in enumerate(attempts):
        for i, step in enumerate(steps):
            src = node_id(step['goal'])
            nodes.setdefault(src, dict(id=src, kind='goal', label=step['goal']))
            if step['accepted']:
                dst = 'qed'
                nodes.setdefault(dst, dict(id=dst, kind='qed', label='QED: Lean accepts the whole proof'))
            elif i + 1 < len(steps) and node_id(steps[i + 1]['goal']) != src:
                dst = node_id(steps[i + 1]['goal'])
                nodes.setdefault(dst, dict(id=dst, kind='goal', label=steps[i + 1]['goal']))
            else:
                # Goal unchanged (or the attempt ran out of actions): a dead-end leaf for this action.
                dst = f'x{a}_{i}'
                last = i + 1 == len(steps)
                nodes[dst] = dict(id=dst, kind='end' if last and step['status'] in PROGRESS else 'fail',
                                  label='out of actions' if last and step['status'] in PROGRESS else step['status'])
            events.append(dict(step, attempt=a, src=src, dst=dst, last=i + 1 == len(steps)))
    return list(nodes.values()), events


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>__TITLE__</title><style>
body{font:14px/1.4 system-ui,sans-serif;margin:0;background:#fafafa;color:#222}
header{padding:10px 16px;background:#fff;border-bottom:1px solid #ddd}
header h1{font-size:17px;margin:0 0 4px}
code,pre{font-family:ui-monospace,Menlo,monospace;font-size:12.5px}
.meta{color:#555;font-size:12.5px}
main{display:grid;grid-template-columns:minmax(380px,40%) 1fr;gap:10px;padding:10px;height:780px}
.col{display:flex;flex-direction:column;gap:8px;min-height:0}
.panel{background:#fff;border:1px solid #ddd;border-radius:6px;padding:8px 10px;overflow:auto}
.panel h2{font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:#666;margin:0 0 4px}
pre{white-space:pre-wrap;margin:0}
#llm{border-left:4px solid #3b6fd8}#lean{border-left:4px solid #7a4fc0}
.status{font-weight:600}.ok{color:#1a7f37}.bad{color:#c62828}.prog{color:#3b6fd8}.back{color:#c77700}
#graph{flex:1;min-height:0;padding:0}svg{width:100%;height:100%}
.controls{display:flex;gap:6px;align-items:center;flex-wrap:wrap}
button{font:inherit;padding:3px 10px}
.edge{fill:none;stroke-width:1.6}.cur{stroke-width:4!important}
text{font-size:10px;font-family:ui-monospace,Menlo,monospace}
#log{font-size:12px}#log div{padding:1px 0;cursor:pointer}#log .now{background:#eef3ff}
@media (max-width:900px){main{grid-template-columns:1fr;height:auto}#graph{height:440px;flex:none}#log{max-height:160px}}
</style></head><body>
<header><h1>__THEOREM__</h1><div class="meta">__META__</div></header>
<main><div class="col">
<div class="panel controls"><button id="prev">&larr;</button><button id="play">Play</button><button id="next">&rarr;</button>
<label>speed <input id="speed" type="range" min="300" max="4000" value="1600"></label><span id="pos"></span></div>
<div class="panel"><h2>Goal the model sees</h2><pre id="goal"></pre></div>
<div class="panel" id="llm"><h2>Model writes (LLM)</h2><pre id="action"></pre></div>
<div class="panel" id="lean"><h2>Lean replies</h2><div id="verdict" class="status"></div><pre id="error"></pre></div>
<div class="panel" style="flex:1"><h2>All steps</h2><div id="log"></div></div>
</div><div class="col"><div class="panel" id="graph"><svg id="svg"></svg></div>
<div class="panel meta">Nodes are Lean goal states; identical states from different attempts merge. Blue edge: the action changed the goal.
Red leaf: Lean rejected the action or the goal did not change. Orange: the harness reverted a step. Green: Lean accepted the whole proof. Hover a node for its goal.</div></div></main>
<script>
const NODES=__NODES__, EV=__EVENTS__;
const C={changed:'#3b6fd8',partial:'#3b6fd8',accepted:'#1a7f37'}, colour=e=>e.accepted?C.accepted:(e.backtrack?'#c77700':(C[e.status]&&!e.dst.startsWith('x')?C[e.status]:'#c62828'));
// Layered layout: depth = first-seen path length from the root over all events.
const depth={},order={},byDepth={};depth[EV[0].src]=0;
EV.forEach(e=>{if(!(e.src in depth))depth[e.src]=0;if(!(e.dst in depth))depth[e.dst]=depth[e.src]+1;});
NODES.forEach(n=>{const d=depth[n.id]??0;(byDepth[d]=byDepth[d]||[]).push(n.id);});
const seen=[];EV.forEach(e=>[e.src,e.dst].forEach(id=>{if(!seen.includes(id))seen.push(id)}));
Object.values(byDepth).forEach(ids=>ids.sort((a,b)=>seen.indexOf(a)-seen.indexOf(b)));
const maxD=Math.max(...Object.keys(byDepth).map(Number)),W=1000,H=Math.max(500,(maxD+1)*110),pos={};
Object.entries(byDepth).forEach(([d,ids])=>ids.forEach((id,i)=>pos[id]=[W*(i+1)/(ids.length+1),50+Number(d)*100]));
const svg=document.getElementById('svg');svg.setAttribute('viewBox',`0 0 ${W} ${H}`);
const NS='http://www.w3.org/2000/svg',mk=(t,a)=>{const el=document.createElementNS(NS,t);for(const k in a)el.setAttribute(k,a[k]);return el};
const gE=mk('g',{}),gN=mk('g',{});svg.append(gE,gN);const nodeEl={},edgeEl={},used={};
NODES.forEach(n=>{const [x,y]=pos[n.id],g=mk('g',{opacity:0});
 const r=n.kind==='goal'?13:(n.kind==='qed'?16:6),fill={goal:'#fff',qed:'#1a7f37',fail:'#c62828',end:'#999'}[n.kind];
 g.append(mk('circle',{cx:x,cy:y,r,fill,stroke:n.kind==='goal'?'#333':fill,'stroke-width':1.5}));
 if(n.kind==='goal'){const t=mk('text',{x:x+17,y:y+4});t.textContent=n.label.split('\n').filter(l=>l.includes('⊢')).map(l=>l.trim()).join(' | ').slice(0,60);g.append(t);}
 if(n.kind==='qed'){const t=mk('text',{x:x+20,y:y+4,'font-weight':'bold',fill:'#1a7f37'});t.textContent='QED';g.append(t);}
 const tt=mk('title',{});tt.textContent=n.label;g.append(tt);gN.append(g);nodeEl[n.id]=g;});
function edge(e,i){const [x1,y1]=pos[e.src],[x2,y2]=pos[e.dst],bend=(y2<=y1)?80:0;
 const p=mk('path',{class:'edge',d:`M${x1},${y1} Q${(x1+x2)/2+bend},${(y1+y2)/2} ${x2},${y2}`,stroke:colour(e),opacity:0});
 if(!(e.src in pos&&e.dst in pos))return p;const tt=mk('title',{});tt.textContent=e.action;p.append(tt);gE.append(p);return p;}
EV.forEach((e,i)=>edgeEl[i]=edge(e,i));
const log=document.getElementById('log');
EV.forEach((e,i)=>{const d=document.createElement('div');d.textContent=`attempt ${e.attempt+1}, step ${e.step+1}: ${e.status}${e.backtrack?' (reverted)':''}`;d.onclick=()=>show(i);log.append(d);});
let cur=-1,timer=null;
function show(k){cur=Math.max(0,Math.min(EV.length-1,k));
 EV.forEach((e,i)=>{const on=i<=cur;edgeEl[i].setAttribute('opacity',on?(i===cur?1:0.55):0);edgeEl[i].classList.toggle('cur',i===cur);
  if(on){nodeEl[e.src].setAttribute('opacity',1);nodeEl[e.dst].setAttribute('opacity',1);}else{}});
 const vis=new Set();EV.slice(0,cur+1).forEach(e=>{vis.add(e.src);vis.add(e.dst)});NODES.forEach(n=>nodeEl[n.id].setAttribute('opacity',vis.has(n.id)?1:0));
 const e=EV[cur];document.getElementById('goal').textContent=e.goal;document.getElementById('action').textContent=e.action||'(empty action)';
 const v=document.getElementById('verdict');
 v.textContent=e.accepted?'accepted: Lean checks the complete proof':(e.status+(e.applied?`, ${e.applied} tactic(s) applied`:'')+(e.backtrack?'; the harness reverts the last step':'')+(e.last&&!e.accepted?'; the attempt ends here':''));
 v.className='status '+(e.accepted?'ok':e.backtrack?'back':(e.status==='changed'||e.status==='partial')?'prog':'bad');
 document.getElementById('error').textContent=e.error;
 document.getElementById('pos').textContent=`step ${cur+1} of ${EV.length}, attempt ${e.attempt+1}`;
 [...log.children].forEach((d,i)=>d.classList.toggle('now',i===cur));log.children[cur].scrollIntoView({block:'nearest'});}
function play(){if(timer){clearInterval(timer);timer=null;document.getElementById('play').textContent='Play';return;}
 document.getElementById('play').textContent='Pause';timer=setInterval(()=>{if(cur>=EV.length-1){play();return;}show(cur+1)},+document.getElementById('speed').value);}
document.getElementById('play').onclick=play;document.getElementById('next').onclick=()=>show(cur+1);document.getElementById('prev').onclick=()=>show(cur-1);
document.addEventListener('keydown',k=>{if(k.key==='ArrowRight')show(cur+1);if(k.key==='ArrowLeft')show(cur-1);if(k.key===' '){k.preventDefault();play();}});
show(0);
</script></body></html>"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--records', type=Path, required=True, help='rollouts.jsonl or demo trace.jsonl')
    parser.add_argument('--task', required=True, help='task_id or problem name (substring match)')
    parser.add_argument('--label', default='', help='model and run label shown on the page')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    attempts, header, counts = load(args.records, args.task)
    if not attempts:
        raise SystemExit(f'No step records match --task {args.task!r} in {args.records}')
    nodes, events = build(attempts)
    accepted = sum(any(s['accepted'] for s in steps) for steps in attempts)
    meta = (f"{html.escape(args.label)} | this theorem: {accepted}/{len(attempts)} attempts accepted | "
            f"whole file: {counts['file_accepted']}/{counts['file_attempts']} attempts accepted, "
            f"{counts['file_solved']}/{counts['file_theorems']} theorems solved | source: {html.escape(str(args.records))}")
    page = (PAGE.replace('__TITLE__', html.escape(args.task)).replace('__THEOREM__', html.escape(header))
            .replace('__META__', meta).replace('__NODES__', json.dumps(nodes, ensure_ascii=False))
            .replace('__EVENTS__', json.dumps(events, ensure_ascii=False)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(page)
    goal_nodes = sum(n['kind'] == 'goal' for n in nodes)
    print(json.dumps(dict(task=args.task, attempts=len(attempts), accepted=accepted, steps=len(events),
                          goal_nodes=goal_nodes, nodes=len(nodes), **counts, output=str(args.output))))


if __name__ == '__main__':
    main()
