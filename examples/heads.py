"""Trusted example for DS41 direct ranks with DSpark loaded."""
from hybridinfer.models.ds41_single import verify_step as builtin_step

graph = True


def head(model, hidden, pick):
    return (pick(model.compute_logits(hidden), hidden.shape[0], hidden.device),)


def sample(draft, hidden, anchor, pick):
    return draft.chain(hidden, anchor, pick)


def verify_step(drafts, prediction):
    return builtin_step(drafts, prediction)


def selftest():
    return verify_step([2, 3, 4, 5, 6], [2, 7, 4, 5, 6, 8]) == (1, [2, 7])
