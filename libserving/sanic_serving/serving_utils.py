"""Utilities for loading model_spec from Redis at serving time."""

import ujson


async def load_model_spec(r):
    """Load the model_spec dict from Redis.

    Falls back to a minimal dict with just the model_name if model_spec
    was not stored (e.g. models serialized before the registry existed).
    """
    raw = await r.get("model_spec")
    if raw:
        return ujson.loads(raw)
    # Fallback: construct a minimal spec from model_name alone
    model_name = await r.get("model_name")
    return {"name": model_name} if model_name else {}


def is_user_embed_model(model_spec):
    return model_spec.get("user_embed_only", False)


def has_separate_features(model_spec):
    return model_spec.get("has_separate_features", False)


def has_cross_seq(model_spec):
    return model_spec.get("has_cross_seq", False)


def has_sparse_seq(model_spec):
    return model_spec.get("has_sparse_seq", False)


def supports_sequence(model_spec):
    return model_spec.get("supports_sequence", False)


def uses_features(model_spec):
    return model_spec.get("uses_features", False)
