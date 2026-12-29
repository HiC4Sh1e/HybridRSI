"""Fixed subprocess entry point for a trusted HybridInfer tree. No campaign commands here."""

from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter


def check_frontend(cases, limit, options):
    import torch
    from hybridinfer import ContinuousBatcher, create

    torch.set_num_threads(1)
    config = dict(model="local", backend="cpu", hardware="cpu", **options)
    worker = create(config)
    reference = create(dict(model="local", backend="cpu", hardware="cpu", max_batch_size=1))
    checked = []
    start = perf_counter()
    try:
        for item in cases:
            prompts, expected = [], []
            for slot, (n, hit) in enumerate(zip(item["lengths"], item["prefix_hits"], strict=True)):
                ids = [slot + 1] * n
                prompts.append(ids)
                # A separate engine computes the entire prompt on a cold, single row.
                reference.reset()
                reference.prefill([ids])
                expected.append(reference.decode(limit)[0])
            # A fresh worker per shape avoids accidental full hits across cases.
            for ids, hit in zip(prompts, item["prefix_hits"], strict=True):
                if hit:
                    worker.prime(ids[:hit])
            response = worker.infer(dict(token_ids=prompts, max_new_tokens=limit))
            if (
                response.get("backend") != "cpu"
                or response["stats"]["source"] != "cpu_wall"
                or response["cache_hits"] != item["prefix_hits"]
                or response["token_ids"] != expected
                or any(len(row) != limit for row in expected)
                or worker.active_ids
            ):
                raise ValueError("CPU output, batch shape or cache hit mismatch")
            checked.append(
                dict(
                    case=item["case"],
                    input_lengths=list(map(len, prompts)),
                    cache_hits=response["cache_hits"],
                    checked_tokens=len(expected) * limit,
                    output_digest=sha256(b"".join(map(bytes, expected))).hexdigest(),
                )
            )
            worker.close()
            worker = create(config)
        # Exercise the queue across a partially prefilled request, not just a fresh engine.
        other = create(config)
        try:
            queue = ContinuousBatcher(worker, chunked_prefill=True)
            queue.submit("short", [8], 1024)
            queue.submit("long", [9] * (worker.config.prefill_chunk + 1), 1024)
            first = queue.tick()
            queue.tick()
            restored = ContinuousBatcher(other, chunked_prefill=True)
            restored.import_state(json.loads(json.dumps(queue.export_state())))
            steps = 0
            while queue.busy:
                if queue.tick() != restored.tick() or steps > 2050:
                    raise ValueError("CPU schedule diverged after restart")
                steps += 1
            if len(first) != 1 or restored.busy or not steps:
                raise ValueError("incomplete CPU queue test")
        finally:
            other.close()
        try:
            worker.infer({"token_ids": [[1], [256]], "max_new_tokens": 1024})
        except ValueError:
            if not worker.health() or worker.active_ids:
                raise ValueError("CPU worker damaged by invalid input")
        else:
            raise ValueError("CPU worker accepted invalid token")
    finally:
        reference.close()
        worker.close()
    return dict(
        passed=True,
        backend="local/cpu",
        torch=str(torch.__version__),
        cases=checked,
        restored_ticks=steps,
        seconds=perf_counter() - start,
    )


def predict(job):
    from hybridinfer.backends.cpu.simulate import simulate

    out = simulate(**job)
    return {
        key: out[key]
        for key in (
            "kind",
            "calibration",
            "plan",
            "shape",
            "rounds",
            "output_tokens",
            "tpot_ms",
            "itl_ms",
            "decode_tps",
            "ttft_ms",
            "acceptance",
            "notes",
            "exposed_us",
            "operator_us",
        )
    }


def main():
    root = Path(sys.argv[1]).resolve(strict=True)
    sys.path.insert(0, str(root))
    import hybridinfer

    if Path(hybridinfer.__file__).resolve() != root / "hybridinfer" / "__init__.py":
        raise ImportError("wrong HybridInfer installation")
    request = json.load(sys.stdin)
    result = {}
    if "frontend" in request:
        result["cpu"] = check_frontend(**request["frontend"])
    # Do not make any predictions until every CPU shape has passed.
    result["estimates"] = [predict(job) for job in request["jobs"]]
    if any(name in sys.modules for name in ("torch_npu", "vllm", "engine")):
        raise RuntimeError("accelerator runtime imported during CPU checks")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
