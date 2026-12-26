"""Cold-process smoke benchmark. No NPU or fitted model is required."""
from hashlib import sha256
import argparse
import json
from pathlib import Path
import time

from adapter import create


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sparse", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    engine = create({"sparse":args.sparse})
    reference = create({})
    latencies = []
    outputs = []
    for i in range(24):
        request = {"token_ids":[(i+j)%32 for j in range(32)],"max_new_tokens":1024}
        before = time.perf_counter_ns()
        result = engine.infer(request)["token_ids"]
        latencies.append((time.perf_counter_ns()-before)/1e6/len(result))
        if len(result) != 1024 or result != reference.infer(request)["token_ids"]:
            raise RuntimeError("greedy outputs diverged")
        outputs.extend(result)
    row = dict(case="tiny", length=32, batch_size=1, tokens=len(outputs), output_tokens=1024,
               accuracy=1, passed=True, prefix_hit_rate=0,
               output_digest=sha256(bytes(outputs)).hexdigest(),
               tpot_ms=sum(latencies)/len(latencies),p95_ms=sorted(latencies)[22])
    args.output.write_text(json.dumps(dict(device="cpu",model="tiny",passed=True,
                                           accuracy=1,results=[row])),encoding="utf8")


if __name__ == "__main__":
    main()
