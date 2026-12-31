"""Apply only reviewed, exact, source-scoped multi-file edits to a disposable copy."""
from pathlib import Path
import ast, json, hashlib, difflib
from .three_intake import digest

def key(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()

def stage(root, changes, approval, preview=False):
    root=root.resolve()
    after={}
    diff=''
    for rel,item in changes.items():
        p=root/rel
        if (p.resolve()!=p or p.is_symlink() or not (
            (p.parent==root/'engine' and p.suffix=='.py') or
            (p.parent==root/'csrc/a3' and p.suffix=='.asc'))):
            raise ValueError(rel)
        if digest(p)!=item['sha256']: raise ValueError('stale '+rel)
        before=s=p.read_text()
        for old,new in item['replace']:
            if not old or s.count(old)!=1: raise ValueError('ambiguous '+rel)
            s=s.replace(old,new)
        if before==s: raise ValueError('empty')
        if p.suffix=='.py': ast.parse(s)
        diff+=''.join(difflib.unified_diff(before.splitlines(True),s.splitlines(True),'a/'+rel,'b/'+rel))
        after[p]=s
    if not after: raise ValueError('no edit')
    if not preview:
        if approval!=key(changes): raise ValueError('review required')
        for p,s in after.items():
            p.write_text(s)
    return diff
