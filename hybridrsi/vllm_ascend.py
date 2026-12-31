"""Single-request vLLM 0.32 adapter for the resident policy backend.

Only stateless, cold-prefix requests. No KV transfer across policy trials.
"""
import itertools
import time


class Driver:
    measurement_metric = "tpot-ms"

    def __init__(self, engine, encode, params):
        self.engine, self.encode, self.params = engine, encode, params
        self.ids = itertools.count()
        self.last_request_metrics = {}

    def health(self):
        return not self.engine.has_unfinished_requests()

    def export_state(self):
        if not self.health():
            raise ValueError("request still in flight")
        return {"prefix_cache": False}

    def import_state(self, state):
        if state != self.export_state():
            raise ValueError("incompatible vLLM state")

    def infer(self, request):
        n = request["max_new_tokens"]
        if n < 2 or not self.health():
            raise ValueError("need idle BS1 engine and at least two output tokens")
        rid = str(next(self.ids))
        tokens, stamps = [], []
        start = time.perf_counter()
        self.engine.add_request(rid, self.encode(request["token_ids"]), self.params(n))
        finished = False
        while self.engine.has_unfinished_requests():
            for row in self.engine.step():
                if row.request_id != rid or len(row.outputs) != 1:
                    raise RuntimeError("unexpected batch")
                delta = row.outputs[0].token_ids
                tokens.extend(delta)
                stamps.extend([time.perf_counter()] * len(delta))
                finished = row.finished
        if not finished or len(tokens) != n:
            raise RuntimeError("incomplete generation")
        self.last_request_metrics = dict(ttft_ms=1000*(stamps[0]-start),
                         tpot_ms=1000*(stamps[-1]-stamps[0])/(n-1))
        return {"token_ids": tokens}

    def close(self):
        self.engine.engine_core.shutdown()


def create(config):
    from vllm.engine.arg_utils import EngineArgs
    from vllm.inputs import tokens_input
    from vllm.sampling_params import RequestOutputKind, SamplingParams
    from vllm.v1.engine.llm_engine import LLMEngine

    args = EngineArgs(**{**config, "max_num_seqs": 1, "skip_tokenizer_init": True,
                         "enable_prefix_caching": False})
    engine = LLMEngine.from_engine_args(args, enable_multiprocessing=False)
    return Driver(engine, tokens_input, lambda n: SamplingParams(
        temperature=0., max_tokens=n, ignore_eos=True, detokenize=False,
        output_kind=RequestOutputKind.DELTA))
