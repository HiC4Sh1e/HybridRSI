"""Exercise the local HybridInfer worker under identical prompts and weights."""
from contextlib import closing
from time import perf_counter


def compare(args):
    import torch
    from hybridinfer import create

    if args.tokens < 2 or not 1 <= args.draft_width <= 8:
        raise ValueError("use at least two output tokens and a draft width of 1..8")
    npu = args.device.split(":")[0] == "npu"
    if not npu and args.device != "cpu":
        raise ValueError("choose cpu or npu:N")
    if not npu:
        torch.set_num_threads(1)
    results, expected = [], None
    for graph in (False, True):
        config = dict(model="local", backend="torch", device=args.device,
                      graph=graph and npu, cpu_trace=graph and not npu)
        with closing(create(config)) as worker:
            for width in (0, args.draft_width):
                request = dict(token_ids=args.prompt, max_new_tokens=args.tokens,
                               draft_width=width, evidence=True)
                warm = worker.infer(request)
                if expected is None:
                    expected = warm["token_ids"]
                worker.synchronize()
                start = perf_counter()
                reply = worker.infer(request)
                worker.synchronize()
                elapsed = (perf_counter()-start)*1000
                stats = reply["stats"]
                backend = ("npu" if npu else "torch.export") if graph else "eager"
                if (not worker.health() or reply["prefix_hits"] != len(args.prompt)
                        or len(expected) != args.tokens or warm["token_ids"] != expected
                        or reply["token_ids"] != expected):
                    raise RuntimeError("decoder output, cache hits or worker health changed")
                if (stats["graph_backend"] != backend or stats["graph_captures"]
                        or (stats["graph_replays"] > 0) != graph
                        or stats["draft_width"] != width or stats["rounds"] < 1
                        or stats["draft_tokens"] != width*stats["rounds"]
                        or not 0 <= stats["effective_accepted_tokens"] <= stats["accepted_tokens"] <= stats["draft_tokens"]):
                    raise RuntimeError("missing graph or speculative verification evidence")
                results.append(dict(elapsed_ms=elapsed, prefix_hits=reply["prefix_hits"], **stats))
    return dict(device=args.device, model="local", token_ids=expected, modes=results)
