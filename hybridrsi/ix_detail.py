"""Additional TP8 evidence. Separate rank-local clocks and decode boundaries."""
from statistics import median
import json
from pathlib import Path

def intervals(samples, modes):
    rows=[]
    for sweep in range(2):
        for pc in range(40):
            series=[pair[sweep][888+12*pc:900+12*pc] for pair in samples]
            if not all(len(r)==12 and r[0] for r in series):
                continue
            mode=modes.get(str(pc)) or modes.get(pc)
            for f in {tuple(r[9:]) for r in series}:
                active,pad,produce=f
                selected=[r for r in series if tuple(r[9:])==f]
                ids=range(9) if active else [0,7,8]
                names=['bank','exit_join']
                if active:names=['project','join','score','wait10','select','wait11']+names
                values=[[r[j]-r[i] for i,j in zip(ids,list(ids)[1:])] for r in selected]
                if min(map(min,values))<0:raise ValueError('nonmonotonic ix_chain')
                rows.append(dict(pc=pc,sweep=sweep,active=active,pad=pad,produce=produce,
                        mode=(mode[1] if mode else None) if pad>16384 else 0,
                        n=len(values),ticks=dict(zip(names,map(median,zip(*values))))))
    for row in rows:
        peers=[x['ticks']['select'] for x in rows if x['pc']!=row['pc'] and row['active']
               and all(x[k]==row[k] for k in ('sweep','pad','active','produce','mode'))]
        row['matched_peers']=len(peers)
        if peers and median(peers):row['select_ratio']=row['ticks']['select']/median(peers)
    return rows

def fence_graph(log, bounds, out):
    import numpy as np
    base,end=map(np.asarray,bounds)
    n=int(end[0]-base[0])
    if log.shape[0]!=8 or base.shape!=(8,) or end.shape!=(8,) or len(set(base))!=1 or len(set(end))!=1 or not 2<=n<=log.shape[1]:
        raise ValueError("unmatched or truncated epochs")
    epoch,start,stop,polls=log[:,:n].transpose(2,0,1)
    if not (epoch==np.arange(base[0]+1,end[0]+1)).all() or (stop<start).any() or (polls<0).any():
        raise ValueError("invalid fence record")
    work=start[:,1:]-stop[:,:-1]
    if (work<0).any():raise ValueError('non-monotone fence')
    # Each epoch merges all publications and fans out to all eight consumers.
    # Common barrier release is an approximation. Do not subtract cross-device clocks.
    span=work.max(0)
    def simulate(devices):
        trial=work.astype(float)
        trial[devices]*=.9
        return float((span-trial.max(0)).sum())
    single=[simulate([d]) for d in range(8)]
    joint=simulate(list(range(8)))
    np.savez_compressed(out/'fence_dag.npz',epochs=epoch[0],start=start,stop=stop,polls=polls,
                        critical=work==span,exposed=work-np.minimum(work,np.partition(work,-2,axis=0)[-2]))
    return dict(epochs=n,dependencies=64*n,rank_order_edges=8*(n-1),scope='tp_fence only, all rank publications to all rank releases',
        virtual_model='common release, inter-fence work -10%, ticks, excludes initial and final tails',
        max_work_ticks=int(span.sum()),wait_inclusive_ticks=(stop-start).sum(1).tolist(),
        solo_ticks=single,joint_ticks=joint,interaction_ticks=joint-sum(single))

def attach(p, root, samples):
    load=lambda name:json.loads((root/name).read_text())
    rows=intervals(samples,load('modes.json'))
    info=p['ix_evidence']=dict(rows=rows)
    if (root/'epochs.npy').exists():
        import numpy as np
        try:info['barriers']=fence_graph(np.load(root/'epochs.npy'),load('bounds.json'),root)
        except ValueError as e:info['barrier_error']=str(e)
    if (root/'scale.json').exists():
        info['scale']={k:v['median_us'] for k,v in load('scale.json').items()}
    # index_score6_body: 192 x 128 x pad BF16 MACs, 192 x pad FP32 mul and add
    cols=sum(r['pad']*r['n'] for r in rows if r['active'])
    if cols and p.get('calibration',{}).get('BF16'):
        c=p['calibration']['BF16']
        work=2*192*128*cols
        traffic=cols*(128*2+192*8+6*2)
        info['score_model']=dict(bf16_flops=work,fp32_flops=384*cols,logical_bytes=traffic,
            intensity=work/traffic,ridge=c['flops_s']/c['bytes_s'],compute_us=work*1e6/c['flops_s'],
            copy_us=traffic*1e6/c['bytes_s'],basis='score only. GM scratch may hit L2. excludes q, gain, conversion, ReLU and synchronization')
    return info

def arithmetic(path,profile):
    """Join separate, same-build replays by rank and kernel, never by timestamps."""
    import csv,math
    from collections import defaultdict
    data=defaultdict(list)
    with Path(path).open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if 'fp4_chain' in row['Name']:
                data[row['Device_id'],row['Name']].append([float(row[k]) for k in ('aic_cube_fops','aiv_vector_fops')])
    ranks={}
    for h in profile['hotspots']:
        if 'fp4_chain' not in h['name']:continue
        group=data.pop((h['device'],h['name']),[])
        if not group or len(group)!=h['calls'] or h['device'] in ranks or not h.get('bytes'):
            raise ValueError('unmatched PMU group')
        cube,vector=map(sum,zip(*group))
        if not all(math.isfinite(x) and x>0 for x in (cube,vector)):raise ValueError('invalid PMU')
        ranks[h['device']]=dict(cube=cube,vector=vector,calls=len(group),
            cube_ops_per_byte=cube/h['bytes'],vector_ops_per_byte=vector/h['bytes'],
            cube_ops_s=cube*1e6/h['value'],vector_ops_s=vector*1e6/h['value'])
    if data or len(ranks)!=8:raise ValueError('incomplete arithmetic ranks')
    return dict(ranks=ranks,source=str(path),basis='separate matched replays, MemoryAccess duration and bytes, CANN FOPS, no dtype breakdown or mixed peak')
