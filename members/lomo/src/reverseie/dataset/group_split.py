"""Document-group splitting independent of task instructions and answers."""
import random


def group_id(row):
    value = row.get("group_id")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("SOURCE_GROUP_ID_REQUIRED")
    return value


def split_indices(rows, dev_fraction=0.2, seed=42):
    if not 0 < dev_fraction < 1:
        raise ValueError("INVALID_DEV_FRACTION")
    identities = [group_id(row) for row in rows]
    groups = sorted(set(identities))
    if len(groups) < 2:
        raise ValueError("INSUFFICIENT_SOURCE_GROUPS")
    random.Random(seed).shuffle(groups)
    count = min(len(groups)-1, max(1, round(len(groups)*dev_fraction)))
    dev = set(groups[:count])
    return ([i for i,g in enumerate(identities) if g not in dev],
            [i for i,g in enumerate(identities) if g in dev])


def assert_disjoint(train, dev):
    # Explicit legacy dev remains usable without metadata; compare every available ID.
    left = {r['group_id'] for r in train if r.get('group_id')}
    right = {r['group_id'] for r in dev if r.get('group_id')}
    if left & right:
        raise ValueError("TRAIN_DEV_GROUP_OVERLAP")


def split_rows(rows, dev_fraction=0.2, seed=42):
    train, dev = split_indices(rows, dev_fraction, seed)
    return [rows[i] for i in train], [rows[i] for i in dev]
