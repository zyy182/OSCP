"""Canonical WebShop task generation, independent of worker/sampling seeds."""
import hashlib
import json
import random
from contextlib import contextmanager


def content_sha256(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def canonical_goal_splits(goal_hashes, eval_count=500):
    """Keep benchmark evaluation ENTRIES, remove only train/test content overlap.

    The source benchmark can contain identical generated goals at distinct indices.
    They are real entries, not identity corruption; do not deduplicate the test set.
    """
    if len(goal_hashes) <= eval_count or eval_count < 1:
        raise ValueError('Canonical catalogue must contain both train and evaluation entries')
    if not all(isinstance(h, str) and len(h) == 64 for h in goal_hashes):
        raise ValueError('Canonical goal hashes must be SHA256 strings')
    held_out = set(goal_hashes[:eval_count])
    training = [i for i in range(eval_count, len(goal_hashes)) if goal_hashes[i] not in held_out]
    excluded = [i for i in range(eval_count, len(goal_hashes)) if goal_hashes[i] in held_out]
    if not training:
        raise ValueError('No disjoint training goals remain')
    return training, list(range(eval_count)), excluded


@contextmanager
def goal_catalog_rng(seed):
    """Cover prices, goal constraints AND ordering; restore the worker RNG afterwards.

    SimServer initialization is synchronous and each Ray worker is a separate process.
    Seeding only shuffle would leave generated prices and goal price bounds inconsistent.
    """
    state = random.getstate()
    try:
        random.seed(int(seed))
        yield
    finally:
        random.setstate(state)
