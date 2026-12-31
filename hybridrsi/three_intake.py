import hashlib, json, csv, collections, sys, re, ast
from pathlib import Path

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def intake(root):
    raw=root/'raw'
    paths=sorted(p for folder in ('raw','engine','csrc') for p in (root/folder).rglob('*') if p.is_file() and p.suffix in {'.py','.asc','.json','.csv'})
    hashes={str(p.relative_to(root)):digest(p) for p in paths}
    scope=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    stats=collections.defaultdict(lambda:[0,0.0])
    lanes=collections.defaultdict(list)
    with (raw/'kernel_details.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            n=re.sub(r'^_Z[0-9]+','',r['Name']).split('I')[0][:60]
            dev=r['Device_id']
            dur=float(r['Duration(us)'])
            stats[n][0]+=1
            stats[n][1]+=dur
            lanes[dev,r['Stream ID']].append((float(r['Start Time(us)']),n))
    streams=[]
    for (d,s),seq in sorted(lanes.items()):
        names=[n for t,n in sorted(seq)]
        streams.append(dict(device=d,stream=s,events=len(names),transitions=collections.Counter(zip(names,names[1:])).most_common(6)))
    index={}
    for p in paths:
        if p.suffix=='.py':
            index[str(p.relative_to(root))]={str(x.lineno):x.name for x in ast.walk(ast.parse(p.read_text())) if isinstance(x,ast.FunctionDef)}
    return dict(scope=scope,files=hashes,workload=json.loads((raw/'input.json').read_text()),
        durations_us_sorted=sorted(stats.items(),key=lambda x:-x[1][1]),streams=streams,python_index=index,
        caution='Raw inclusive time, may include warmup, overlapping streams and profiling overhead. Verify boundaries.',
        task='Minimize decode TPOT preserving outputs, model and TP8 placement. Analyze algorithm, schedule and operator independently. For each submit layer, evidence (raw file and location), source (file and line), hypothesis, changes, risks, falsification, missing evidence. No optimization if unsupported.')

if __name__=='__main__':
    print(json.dumps(intake(Path(sys.argv[1])),indent=2))
