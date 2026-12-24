"""Coordination before trusted, rank-local updates. All ranks enter in lockstep."""
import hashlib
import json


def agree(payload, *, device, error=None):
    """Keep local validation failures in the vote, including a failed file read."""
    import torch
    from torch import distributed as dist

    if not dist.is_initialized():
        raise RuntimeError("an initialized process group is required")
    try:
        raw = json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    except (TypeError, ValueError) as exc:
        error, raw = exc, b""
    vote = torch.tensor([int(error is None), *hashlib.sha256(raw).digest()],
                        dtype=torch.int32, device=device)
    votes = [torch.empty_like(vote) for _ in range(dist.get_world_size())]
    dist.all_gather(votes, vote)
    rows = torch.stack(votes).tolist()
    failed = [i for i, row in enumerate(rows) if not row[0]]
    if failed:
        raise RuntimeError(f"decode update refused by ranks {failed}") from error
    if any(row != rows[0] for row in rows):
        raise RuntimeError("inconsistent decode update across ranks")


def update_ranks(worker, root=None, path=None, probe=None, *, undo=False):
    """Call on every quiescent DS41 rank in the same process group, in order.

    This is a control-plane vote. A transport or kernel failure inside a TP
    collective requires retiring the process group, as for ordinary inference.
    """
    from .runtime import load_decode

    device = worker.target.pages.device
    failure = None
    hooks, digest = {}, None
    try:
        if undo:
            if path is not None or probe is not None:
                raise ValueError("undo does not take a candidate or probe")
        else:
            hooks, digest = load_decode(root, path)
            if not isinstance(probe, dict):
                raise ValueError("decode update needs a probe")
    except Exception as exc:
        failure = exc

    def vote(payload, error=None):
        agree(payload, device=device, error=error)

    vote(dict(undo=undo, digest=digest, probe=probe), failure)
    if undo:
        worker.undo_decode(consensus=vote)
    else:
        worker.apply_decode(hooks, digest, probe, consensus=vote)
    return worker.decode_status()
