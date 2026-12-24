"""Example trusted update for the HybridInfer local adapter, without new weights."""
import torch

graph = True
draft_width = 2


def propose(successor, anchor, width):
    """Repeat the anchor. Useful for testing rejection on non-repetitive inputs."""
    return [anchor] * width


def verify(model, tokens, history, valid, width):
    """Unroll causal steps in the graph and retain every possible KV frontier."""
    state = history
    appended = [history]
    predictions = []
    for i in range(width + 1):
        ids, state, valid = model.decode(tokens[:, i], state, valid)
        predictions.append(ids)
        appended.append(state[..., -1:, :])
    return torch.stack(predictions, dim=1), torch.cat(appended, dim=-2)


def selftest():
    return propose({1: 2}, 1, 2) == [1, 1]
