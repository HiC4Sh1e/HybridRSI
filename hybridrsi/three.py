"""Opt-in HybridRSI three-layer turn. Separate private analyst inbox and reviewed execution."""
import time, json, uuid, sys, math, os
from pathlib import Path
from .three_intake import intake,digest
from .three_edit import key,stage
from .coder import coding_agent

LAYERS={'algorithm','schedule','operator'}
def freeze(p,data):
    with p.open('x') as f: json.dump(data,f,indent=2,ensure_ascii=False)

def rank(data,response):
    if response['scope']!=data['scope']: raise ValueError('stale response')
    seen=set()
    ready=[]
    for item in response['plans']:
        layer=item['layer']
        if layer not in LAYERS: raise ValueError('layer')
        seen.add(layer)
        if not item.get('hypothesis') or not item.get('falsify'): raise ValueError('unfalsifiable')
        if item.get('probe'): continue
        for field,dirs in [('raw',('raw/',)),('source',('engine/','csrc/'))]:
            refs=item[field]
            if not refs: raise ValueError('unanchored')
            for rel,location in refs:
                if rel not in data['files'] or not rel.startswith(dirs) or not location:
                    raise ValueError('unknown evidence')
        if not item['change'] or not item['risk']: raise ValueError('incomplete')
        exposure,fraction,cost,confidence=[float(item[x]) for x in ('exposed_ms','fraction','cost_ms','confidence')]
        if not (all(map(math.isfinite,[exposure,fraction,cost,confidence])) and exposure>=0 and cost>=0 and 0<=fraction<=1 and 0<=confidence<=1):
            raise ValueError('estimate')
        score=(exposure*fraction-cost)*confidence
        if score>0: ready.append(dict(item,score=score))
    if seen!=LAYERS: raise ValueError('missing layer')
    return sorted(ready,key=lambda x:-x['score'])

def turn(root,out,respond,feedback=None):
    data=intake(root)
    freeze(out/'input.json',data)
    def ask(action,**kw):
        q=dict(action=action,id=uuid.uuid4().hex,role='agent',root=str(root.resolve()),scope=data['scope'],**kw)
        freeze(out/(action+'.request.json'),q)
        a=respond(q)
        freeze(out/(action+'.reply.json'),a)
        if a.get('stop'): raise RuntimeError('agent stopped')
        if a.get('id')!=q['id'] or a.get('scope')!=data['scope']: raise ValueError('wrong round')
        return a
    a=ask('analyze',profile=data,feedback=feedback,
        response_schema='Echo id and scope. plans list covering algorithm, schedule, operator. Each needs layer, hypothesis, falsify and either probe (missing evidence) or raw and source lists of [path,location], change, risk, exposed_ms per token, fraction recoverable, cost_ms per token, confidence 0..1. Explain numbers and dependencies. No double counting.')
    ranked=rank(data,a)
    freeze(out/'ranked.json',ranked)
    freeze(out/'probes.json',[p for p in a['plans'] if p.get('probe')])
    if not ranked: return 'probe'
    choice=ranked[0]
    answer=ask('edit',choice=choice,files=data['files'],
        response_schema='Echo id and scope. changes keyed by engine/*.py or csrc/a3/*.asc (csrc/ files map into a3), values {sha256,replace:[[unique old,new]]}. Or probe. Preserve evaluation, outputs, cache and TP synchronization.')
    if answer.get('probe'): return 'probe'
    if intake(root)['scope']!=data['scope']: raise ValueError('input drift')
    changes=answer['changes']
    cited={rel for rel,_ in choice['source']}
    if not changes or not any(name.replace('csrc/a3/','csrc/') in cited for name in changes):
        raise ValueError('unrelated edit')
    for name,edit in changes.items():
        if data['files'].get(name.replace('csrc/a3/','csrc/'))!=edit['sha256']: raise ValueError('wrong source')
    freeze(out/'decision.json',dict(choice=choice,scope=data['scope'],approval=key(changes),request=qhash(out)))
    return key(changes)

def qhash(out):
    return {f.name:digest(f) for f in out.glob('*.json') if f.name!='decision.json'}

def review(root,out,work,approval=None):
    data=intake(root)
    a=json.loads((out/'edit.reply.json').read_text())
    q=json.loads((out/'edit.request.json').read_text())
    if a['scope']!=data['scope'] or a['id']!=q['id'] or q['scope']!=a['scope']: raise ValueError('stale edit')
    ticket=json.loads((out/'decision.json').read_text())
    if ticket['request']!=qhash(out) or key(a['changes'])!=ticket['approval']: raise ValueError('round drift')
    for rel,h in data['files'].items():
        if not rel.startswith('raw/') and digest(work/rel.replace('csrc/','csrc/a3/'))!=h: raise ValueError('worktree drift')
    diff=stage(work,a['changes'],approval,approval is None)
    print(diff,key(a['changes']))

def main(argv):
    if not argv or argv[0] in ('-h','--help'):
        print('three turn SNAPSHOT NEW_ROUND [FEEDBACK.json] | three review SNAPSHOT ROUND WORKTREE [APPROVAL_SHA256]')
        return
    action,root,out,*rest=argv
    root,out=Path(root),Path(out)
    if action=='turn':
        out.mkdir(parents=True)
        inbox=out/'inbox'
        inbox.mkdir()
        deadline=time.monotonic()+3600
        agent=coding_agent(os.getenv('RSI_CODER','current'),inbox,lambda:deadline-time.monotonic())
        print(turn(root,out,agent,json.loads(Path(rest[0]).read_text()) if rest else None))
    elif action=='review': review(root,out,Path(rest[0]),*rest[1:])
    else: raise ValueError(action)


if __name__=='__main__': main(sys.argv[1:])
