"""Tiny deterministic CPU language-model example. Replace with your own backend."""


class Engine:
    def __init__(self, config):
        self.previous = []
        self.sparse = bool(config.get("sparse"))
        self.head = [[((k+7)*(v+3) % 13 - 6) if (k+v) % 4 == 0 else 0
                      for k in range(32)] for v in range(32)]
        self.packed = [[(i, w) for i, w in enumerate(row) if w] for row in self.head]

    def health(self):
        return len(self.head) == 32

    def infer(self, request):
        tokens = request["token_ids"]
        if not tokens or not all(type(t) is int and 0 <= t < 32 for t in tokens):
            raise ValueError("expected token ids in [0,32)")
        hits = 0
        for a, b in zip(self.previous, tokens):
            if a != b:
                break
            hits += 1
        self.previous = list(tokens)
        state = list(tokens[-32:])
        state = [0]*(32-len(state)) + state
        result = []
        for _ in range(request.get("max_new_tokens", 4)):
            if self.sparse:
                scores = [sum(state[k]*w for k, w in row) for row in self.packed]
            else:
                scores = [sum(x*w for x, w in zip(state, row)) for row in self.head]
            token = max(range(32), key=scores.__getitem__)
            result.append(token)
            state = state[1:] + [token]
        return {"token_ids": result, "prefix_hits": hits}

    def export_state(self):
        return {"schema": 1, "previous": self.previous}

    def import_state(self, state):
        if state["schema"] != 1:
            raise ValueError("incompatible snapshot")
        self.previous = list(state["previous"])


def create(config):
    return Engine(config)
