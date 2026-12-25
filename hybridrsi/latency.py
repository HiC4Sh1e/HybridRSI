"""Host packet delivery and amortized ITL. No assumptions about client streaming."""
from math import ceil, isfinite


def _distribution(prefix, weighted):
    """Nearest-rank percentiles over emitted tokens without expanding large packets."""
    keys = [prefix+"_"+k+"_ms" for k in ("mean","p50","p90","p95","p99","max")]
    if not weighted:
        return dict.fromkeys(keys)
    data = sorted(weighted)
    n = sum(weight for _,weight in data)
    out = [sum(x*w for x,w in data)/n]
    i,seen = 0,0
    for q in (50,90,95,99):
        threshold = ceil(q*n/100)
        while seen+data[i][1] < threshold:
            seen += data[i][1]
            i += 1
        out.append(data[i][0])
    out.append(data[-1][0])
    return dict(zip(keys,out))


def delivery_metrics(rows):
    """Pool real intervals. All timestamps are in ms relative to the same request origin."""
    arrival, amortized, gaps = [], [], []
    active = intervals = accepted = proposed = raw_accepted = 0
    zero = rounds = 0
    estimated = False
    coverage = set()
    for row in rows:
        last = row["ttft_ms"]
        width,kept = row.get("draft_width"),row.get("kept")
        packets = row["packets"]
        if width is not None or kept is not None:
            if (type(width) is not int or width<1 or not isinstance(kept,list)
                    or len(kept)!=len(packets)):
                raise ValueError("invalid speculation metadata")
        count_rounds = row.get("decode_rounds", len(packets))
        if (type(count_rounds) is not int or count_rounds < 0 or bool(count_rounds) != bool(packets)
                or width is not None and count_rounds != len(packets)):
            raise ValueError("invalid decode round count")
        if packets:
            estimated |= row.get("itl_estimated", "decode_rounds" not in row and width is None)
            rounds += count_rounds
            coverage.add(width)
        for i,(time,count) in enumerate(packets):
            dt = time-last
            last = time
            if not isfinite(dt) or dt<0 or type(count) is not int or count<1:
                raise ValueError("invalid token interval")
            active += 1
            intervals += count
            arrival.append((dt,1))
            zero += count-1+int(dt==0)
            if count>1:
                arrival.append((0.,count-1))
            amortized.append((dt/count,count))
            gaps.append((dt,1))
            if width is not None:
                raw = kept[i]
                if (type(raw) is not int or not count<=raw<=width+1 or
                        (i+1<len(packets) and raw!=count)):
                    raise ValueError("invalid clipped speculative packet")
                raw_accepted += raw-1
                accepted += min(raw-1,count)
                proposed += width
    if len(coverage)>1:
        raise ValueError("inconsistent speculation metadata across requests")
    return dict(itl_ms=sum(dt for dt, _ in gaps)/rounds if rounds else None,
                decode_rounds=rounds, itl_estimated=estimated,
                tokens_per_round=intervals/rounds if rounds else None,
                itl_samples=intervals, packet_count=active,
                speculation_width=next(iter(coverage),None),
                zero_itl_fraction=zero/intervals if intervals else None,
                emitted_per_packet=intervals/active if active else None,
                draft_proposals=proposed or None,
                accepted_drafts=accepted if proposed else None,
                acceptance=accepted/proposed if proposed else None,
                raw_acceptance=raw_accepted/proposed if proposed else None,
                **_distribution("itl",arrival), **_distribution("amortized_itl",amortized),
                **_distribution("packet_gap",gaps))
