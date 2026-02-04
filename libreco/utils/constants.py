"""Backward-compatible StrEnum wrappers — delegates to the central ModelRegistry.

These enums are kept so existing code that imports them still works, but all new
code should use ``from libreco.utils.registry import spec`` directly.
"""

import warnings
from enum import Enum, unique

from .registry import REGISTRY


class StrEnum(str, Enum):
    @classmethod
    def contains(cls, x):
        warnings.warn(
            f"{cls.__name__}.contains() is deprecated, use "
            f"libreco.utils.registry.spec(name) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return x in cls.__members__.values()


@unique
class FeatModels(StrEnum):
    WIDEDEEP = "WideDeep"
    FM = "FM"
    DEEPFM = "DeepFM"
    YOUTUBERETRIEVAL = "YouTubeRetrieval"
    YOUTUBERANKING = "YouTubeRanking"
    AUTOINT = "AutoInt"
    DIN = "DIN"
    GRAPHSAGE = "GraphSage"
    GRAPHSAGEDGL = "GraphSageDGL"
    PINSAGE = "PinSage"
    PINSAGEDGL = "PinSageDGL"
    TWOTOWER = "TwoTower"
    TRANSFORMER = "Transformer"
    SIM = "SIM"


@unique
class SequenceModels(StrEnum):
    YOUTUBERETRIEVAL = "YouTubeRetrieval"
    YOUTUBERANKING = "YouTubeRanking"
    DIN = "DIN"
    RNN4REC = "RNN4Rec"
    CASER = "Caser"
    WAVENET = "WaveNet"
    TRANSFORMER = "Transformer"
    SIM = "SIM"


@unique
class TfTrainModels(StrEnum):
    SVD = "SVD"
    SVDPP = "SVDpp"
    NCF = "NCF"
    BPR = "BPR"
    WIDEDEEP = "WideDeep"
    FM = "FM"
    DEEPFM = "DeepFM"
    YOUTUBERETRIEVAL = "YouTubeRetrieval"
    YOUTUBERANKING = "YouTubeRanking"
    AUTOINT = "AutoInt"
    DIN = "DIN"
    RNN4REC = "RNN4Rec"
    CASER = "Caser"
    WAVENET = "WaveNet"
    TWOTOWER = "TwoTower"
    TRANSFORMER = "Transformer"
    SIM = "SIM"


@unique
class EmbeddingModels(StrEnum):
    SVD = "SVD"
    SVDPP = "SVDpp"
    ALS = "ALS"
    BPR = "BPR"
    YOUTUBERETRIEVAL = "YouTubeRetrieval"
    ITEM2VEC = "Item2Vec"
    RNN4REC = "RNN4Rec"
    CASER = "Caser"
    WAVENET = "WaveNet"
    DEEPWALK = "DeepWalk"
    NGCF = "NGCF"
    LIGHTGCN = "LightGCN"
    GRAPHSAGE = "GraphSage"
    GRAPHSAGEDGL = "GraphSageDGL"
    PINSAGE = "PinSage"
    PINSAGEDGL = "PinSageDGL"
    TWOTOWER = "TwoTower"


@unique
class SageModels(StrEnum):
    GRAPHSAGE = "GraphSage"
    GRAPHSAGEDGL = "GraphSageDGL"
    PINSAGE = "PinSage"
    PINSAGEDGL = "PinSageDGL"


@unique
class UserEmbedModels(StrEnum):
    """Models can only generate user embeddings dynamically."""

    YOUTUBERETRIEVAL = "YouTubeRetrieval"
    RNN4REC = "RNN4Rec"
    CASER = "Caser"
    WAVENET = "WaveNet"


# ---- Cross-check: enum members must agree with registry ----
def _validate_enum_vs_registry():
    _ENUM_REGISTRY_MAP = {
        FeatModels: "uses_features",
        SequenceModels: "supports_sequence",
        EmbeddingModels: "is_embedding_model",
        SageModels: "is_sage_model",
        UserEmbedModels: "user_embed_only",
    }
    for enum_cls, attr in _ENUM_REGISTRY_MAP.items():
        enum_names = {m.value for m in enum_cls}
        registry_names = set(REGISTRY.filter(**{attr: True}))
        if enum_names != registry_names:
            diff = enum_names.symmetric_difference(registry_names)
            warnings.warn(
                f"{enum_cls.__name__} is out of sync with registry "
                f"(attribute={attr!r}): {diff}",
                UserWarning,
                stacklevel=2,
            )


_validate_enum_vs_registry()
