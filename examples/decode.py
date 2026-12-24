"""Reviewed example for a local CPU torch.export or Ascend TensorGraphs worker."""
from hybridinfer.models.local_verify import VerifyBlock

draft_width = 3
graph = True


def selftest():
    return propose({3: 4}, 3, 3) == [4, 4, 4]


def propose(successor, anchor, width):
    # Reuse the most recent successor as a constant draft.
    return [successor.get(anchor, anchor)] * width


def verify(model, tokens, history, valid, width):
    predicted, states = VerifyBlock(model, width)(tokens, history, valid)
    return predicted.contiguous(), states.contiguous()
