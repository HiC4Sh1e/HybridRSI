"""Rank fixed-depth speculative decoding trials against paired greedy outputs."""
from statistics import mean

def candidates(main_ms, tail_ms):
    main = [dict(HCCL_BUFFSIZE='256'), dict(MC2='1'),
            dict(MC2='1', HCCL_BUFFSIZE='256')]
    tail = [dict(DSPARK_HOIST_CONTEXT_KV='1'),dict(DSPARK_NO_TOPK_SHARE='1')]
    return [{}] + (main + tail if main_ms >= tail_ms else tail + main) + [
        dict(HCCL_BUFFSIZE='256', DSPARK_HOIST_CONTEXT_KV='1'),
        dict(MC2='1', DSPARK_HOIST_CONTEXT_KV='1')]

def score(rows, baseline):
    ref = {(x['case'], x['input_digest'], x['n']): x['digest'] for x in baseline}
    if len(rows) != len(ref) or len(set(x['case'] for x in rows)) != len(ref):
        raise ValueError('Incomplete case set')
    counts = [0]*7
    mismatch = []
    rounds = 0
    for x in rows:
        if ref[x['case'], x['input_digest'], x['n']] != x['digest']:
            mismatch.append(x['case'])
        p = x['positions']
        if (len(p)!=7 or sum(p)!=x['accepted_count'] or
            x['drafted']!=7*x['rounds'] or not x['rounds'] or
            any(a<b for a,b in zip([x['rounds']]+p,p+[0]))):
            raise ValueError('Invalid K7 counters')
        rounds += x['rounds']
        counts = [a+b for a,b in zip(counts,p)]
    accepted = sum(counts)/rounds
    ms = mean(x['tpot_ms'] for x in rows)
    return dict(rounds=rounds, positions=counts, survival=[v/rounds for v in counts],
                accepted=accepted, tpot=ms, mismatch=mismatch,
                target=not mismatch and accepted>=5)
