"""Centralized model registry — single source of truth for algorithm capabilities."""
import warnings
from dataclasses import dataclass, field, asdict


@dataclass(frozen=True)
class ModelSpec:
    name: str
    backend: str  # "tf", "torch", "cython", "gensim", "rust"
    uses_features: bool = False
    supports_sequence: bool = False
    is_embedding_model: bool = False
    is_sage_model: bool = False
    user_embed_only: bool = False
    serving_mode: str = "tf"  # "knn", "embed", "online", "tf"
    trainer_class_hint: str = "default"  # "default", "wide_deep", "youtube_retrieval", "graph", "none"
    has_separate_features: bool = False
    has_sparse_seq: bool = False
    has_cross_seq: bool = False
    has_dual_seq: bool = False
    has_user_id_embed: bool = False

    def to_dict(self):
        d = asdict(self)
        d["schema_version"] = 1
        return d


class ModelRegistry:
    def __init__(self):
        self._specs = {}

    def register(self, spec: ModelSpec):
        self._specs[spec.name] = spec

    def get(self, name: str) -> ModelSpec:
        if name not in self._specs:
            raise KeyError(f"Unknown model: {name!r}. Did you forget to register it?")
        return self._specs[name]

    def all_names(self):
        return list(self._specs.keys())

    def filter(self, **kwargs):
        return [
            s.name for s in self._specs.values()
            if all(getattr(s, k) == v for k, v in kwargs.items())
        ]

    def validate(self, known_names):
        known = set(known_names)
        registered = set(self._specs.keys())
        missing = known - registered
        extra = registered - known
        if missing or extra:
            raise ValueError(
                f"Registry mismatch. Missing: {missing or 'none'}, Extra: {extra or 'none'}"
            )


def build_default_registry():
    r = ModelRegistry()
    _specs = [
        # --- Collaborative filtering (no features, no TF/Torch training) ---
        ModelSpec("UserCF", backend="cython", serving_mode="knn", trainer_class_hint="none"),
        ModelSpec("RsUserCF", backend="rust", serving_mode="knn", trainer_class_hint="none"),
        ModelSpec("ItemCF", backend="cython", serving_mode="knn", trainer_class_hint="none"),
        ModelSpec("RsItemCF", backend="rust", serving_mode="knn", trainer_class_hint="none"),
        ModelSpec("Swing", backend="rust", serving_mode="knn", trainer_class_hint="none"),

        # --- TF pure models (no features) ---
        ModelSpec("SVD", backend="tf", is_embedding_model=True, serving_mode="embed"),
        ModelSpec("SVDpp", backend="tf", is_embedding_model=True, serving_mode="embed"),
        ModelSpec("NCF", backend="tf", serving_mode="tf"),
        ModelSpec("BPR", backend="tf", is_embedding_model=True, serving_mode="embed"),

        # --- Cython/Gensim pure models ---
        ModelSpec("ALS", backend="cython", is_embedding_model=True, serving_mode="embed", trainer_class_hint="none"),
        ModelSpec("Item2Vec", backend="gensim", is_embedding_model=True, serving_mode="embed", trainer_class_hint="none"),
        ModelSpec("DeepWalk", backend="gensim", is_embedding_model=True, serving_mode="embed", trainer_class_hint="none"),

        # --- TF feature models (non-sequence) ---
        ModelSpec("FM", backend="tf", uses_features=True, serving_mode="online"),
        ModelSpec("WideDeep", backend="tf", uses_features=True, serving_mode="online", trainer_class_hint="wide_deep"),
        ModelSpec("DeepFM", backend="tf", uses_features=True, serving_mode="online"),
        ModelSpec("AutoInt", backend="tf", uses_features=True, serving_mode="online"),

        # --- TF feature+sequence models ---
        ModelSpec("DIN", backend="tf", uses_features=True, supports_sequence=True, serving_mode="online", has_cross_seq=True),
        ModelSpec("YouTubeRanking", backend="tf", uses_features=True, supports_sequence=True, serving_mode="online", has_cross_seq=True),
        ModelSpec("YouTubeRetrieval", backend="tf", uses_features=True, supports_sequence=True, is_embedding_model=True, user_embed_only=True, serving_mode="online", trainer_class_hint="youtube_retrieval", has_sparse_seq=True),

        # --- TF pure sequence models ---
        ModelSpec("RNN4Rec", backend="tf", supports_sequence=True, is_embedding_model=True, user_embed_only=True, serving_mode="online", has_user_id_embed=False),
        ModelSpec("Caser", backend="tf", supports_sequence=True, is_embedding_model=True, user_embed_only=True, serving_mode="online", has_user_id_embed=True),
        ModelSpec("WaveNet", backend="tf", supports_sequence=True, is_embedding_model=True, user_embed_only=True, serving_mode="online", has_user_id_embed=True),

        # --- TF feature models with special structure ---
        ModelSpec("TwoTower", backend="tf", uses_features=True, is_embedding_model=True, serving_mode="online", has_separate_features=True),
        ModelSpec("Transformer", backend="tf", uses_features=True, supports_sequence=True, serving_mode="online"),
        ModelSpec("SIM", backend="tf", uses_features=True, supports_sequence=True, serving_mode="online", has_dual_seq=True),

        # --- Torch graph models ---
        ModelSpec("NGCF", backend="torch", is_embedding_model=True, serving_mode="embed"),
        ModelSpec("LightGCN", backend="torch", is_embedding_model=True, serving_mode="embed"),
        ModelSpec("GraphSage", backend="torch", uses_features=True, is_embedding_model=True, is_sage_model=True, serving_mode="embed", trainer_class_hint="graph"),
        ModelSpec("GraphSageDGL", backend="torch", uses_features=True, is_embedding_model=True, is_sage_model=True, serving_mode="embed", trainer_class_hint="graph"),
        ModelSpec("PinSage", backend="torch", uses_features=True, is_embedding_model=True, is_sage_model=True, serving_mode="embed", trainer_class_hint="graph"),
        ModelSpec("PinSageDGL", backend="torch", uses_features=True, is_embedding_model=True, is_sage_model=True, serving_mode="embed", trainer_class_hint="graph"),
    ]
    for s in _specs:
        r.register(s)
    return r


REGISTRY = build_default_registry()


def spec(model_name: str) -> ModelSpec:
    """Look up a model's capabilities by name."""
    return REGISTRY.get(model_name)
