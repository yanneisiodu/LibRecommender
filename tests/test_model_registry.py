"""Tests for the centralized ModelRegistry refactor.

Tests that require TF or Torch are skipped if those frameworks aren't available
or are broken on the current machine.
"""

import json
import os
import tempfile
import warnings

import pytest


def _tf_available():
    try:
        import tensorflow
        return True
    except Exception:
        return False


def _torch_available():
    try:
        import torch
        return True
    except ImportError:
        return False


def _ujson_available():
    try:
        import ujson
        return True
    except ImportError:
        return False


requires_tf = pytest.mark.skipif(not _tf_available(), reason="TensorFlow not available")
requires_torch = pytest.mark.skipif(not _torch_available(), reason="PyTorch not available")
requires_ujson = pytest.mark.skipif(not _ujson_available(), reason="ujson not available")


# ---- Registry core tests (no TF/Torch dependencies) ----

class TestModelSpec:
    def test_spec_is_frozen(self):
        from libreco.utils.registry import ModelSpec
        s = ModelSpec("TestModel", backend="tf")
        with pytest.raises(AttributeError):
            s.name = "Changed"

    def test_to_dict_includes_schema_version(self):
        from libreco.utils.registry import ModelSpec
        s = ModelSpec("TestModel", backend="tf", uses_features=True)
        d = s.to_dict()
        assert d["schema_version"] == 1
        assert d["name"] == "TestModel"
        assert d["backend"] == "tf"
        assert d["uses_features"] is True

    def test_defaults(self):
        from libreco.utils.registry import ModelSpec
        s = ModelSpec("X", backend="cython")
        assert s.uses_features is False
        assert s.supports_sequence is False
        assert s.is_embedding_model is False
        assert s.serving_mode == "tf"
        assert s.trainer_class_hint == "default"


class TestModelRegistry:
    def test_register_and_get(self):
        from libreco.utils.registry import ModelRegistry, ModelSpec
        r = ModelRegistry()
        s = ModelSpec("A", backend="tf")
        r.register(s)
        assert r.get("A") is s

    def test_get_unknown_raises(self):
        from libreco.utils.registry import ModelRegistry
        r = ModelRegistry()
        with pytest.raises(KeyError, match="Unknown model"):
            r.get("DoesNotExist")

    def test_all_names(self):
        from libreco.utils.registry import ModelRegistry, ModelSpec
        r = ModelRegistry()
        r.register(ModelSpec("A", backend="tf"))
        r.register(ModelSpec("B", backend="torch"))
        assert set(r.all_names()) == {"A", "B"}

    def test_filter(self):
        from libreco.utils.registry import ModelRegistry, ModelSpec
        r = ModelRegistry()
        r.register(ModelSpec("A", backend="tf", uses_features=True))
        r.register(ModelSpec("B", backend="torch", uses_features=False))
        r.register(ModelSpec("C", backend="tf", uses_features=True))
        assert set(r.filter(uses_features=True)) == {"A", "C"}
        assert r.filter(backend="torch") == ["B"]

    def test_validate_exact_match(self):
        from libreco.utils.registry import ModelRegistry, ModelSpec
        r = ModelRegistry()
        r.register(ModelSpec("A", backend="tf"))
        r.register(ModelSpec("B", backend="tf"))
        r.validate(["A", "B"])  # should not raise

    def test_validate_mismatch(self):
        from libreco.utils.registry import ModelRegistry, ModelSpec
        r = ModelRegistry()
        r.register(ModelSpec("A", backend="tf"))
        with pytest.raises(ValueError, match="Registry mismatch"):
            r.validate(["A", "B"])


class TestDefaultRegistry:
    def test_has_31_models(self):
        from libreco.utils.registry import REGISTRY
        assert len(REGISTRY.all_names()) == 31

    def test_known_models_present(self):
        from libreco.utils.registry import spec
        for name in ["SVD", "BPR", "DIN", "YouTubeRetrieval", "GraphSage", "LightGCN"]:
            s = spec(name)
            assert s.name == name

    def test_spec_convenience_function(self):
        from libreco.utils.registry import spec
        s = spec("WideDeep")
        assert s.uses_features is True
        assert s.trainer_class_hint == "wide_deep"

    def test_collaborative_models_have_no_features(self):
        from libreco.utils.registry import spec
        for name in ["UserCF", "ItemCF", "RsUserCF", "RsItemCF", "Swing"]:
            assert spec(name).uses_features is False
            assert spec(name).trainer_class_hint == "none"

    def test_embedding_models(self):
        from libreco.utils.registry import REGISTRY
        embed_models = set(REGISTRY.filter(is_embedding_model=True))
        for name in ["SVD", "SVDpp", "BPR", "ALS", "NGCF", "LightGCN", "TwoTower"]:
            assert name in embed_models

    def test_sequence_models(self):
        from libreco.utils.registry import REGISTRY
        seq_models = set(REGISTRY.filter(supports_sequence=True))
        for name in ["DIN", "YouTubeRetrieval", "RNN4Rec", "Caser", "WaveNet", "SIM"]:
            assert name in seq_models

    def test_sage_models(self):
        from libreco.utils.registry import REGISTRY
        sage = set(REGISTRY.filter(is_sage_model=True))
        assert sage == {"GraphSage", "GraphSageDGL", "PinSage", "PinSageDGL"}

    def test_user_embed_only_models(self):
        from libreco.utils.registry import REGISTRY
        ue = set(REGISTRY.filter(user_embed_only=True))
        assert ue == {"YouTubeRetrieval", "RNN4Rec", "Caser", "WaveNet"}

    def test_youtube_retrieval_has_sparse_seq(self):
        from libreco.utils.registry import spec
        assert spec("YouTubeRetrieval").has_sparse_seq is True

    def test_din_has_cross_seq(self):
        from libreco.utils.registry import spec
        assert spec("DIN").has_cross_seq is True
        assert spec("YouTubeRanking").has_cross_seq is True

    def test_twotower_has_separate_features(self):
        from libreco.utils.registry import spec
        assert spec("TwoTower").has_separate_features is True

    def test_sim_has_dual_seq(self):
        from libreco.utils.registry import spec
        assert spec("SIM").has_dual_seq is True


class TestConstantsCompatibility:
    """Verify the backward-compatible StrEnum wrappers still work."""

    def test_contains_works_with_deprecation_warning(self):
        from libreco.utils.constants import FeatModels
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = FeatModels.contains("WideDeep")
            assert result is True
            assert len(w) == 1
            assert issubclass(w[0].category, DeprecationWarning)
            assert "deprecated" in str(w[0].message).lower()

    def test_contains_returns_false_for_unknown(self):
        from libreco.utils.constants import FeatModels
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            assert FeatModels.contains("NotAModel") is False

    def test_enum_members_accessible(self):
        from libreco.utils.constants import SequenceModels
        assert SequenceModels.DIN.value == "DIN"

    def test_cross_validation_runs_on_import(self):
        """The _validate_enum_vs_registry call should not produce warnings
        if enums and registry are in sync."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            import importlib
            from libreco.utils import constants
            importlib.reload(constants)
            # Filter for UserWarning from our validation
            sync_warnings = [x for x in w if "out of sync" in str(x.message)]
            assert len(sync_warnings) == 0, f"Sync warnings: {sync_warnings}"


@requires_tf
class TestDispatchRefactor:
    def test_select_trainer_class_tf(self):
        """select_trainer_class returns the right TF trainer class."""
        from libreco.training.dispatch import select_trainer_class
        cls = select_trainer_class("SVD")
        assert cls.__name__ == "TensorFlowTrainer"

    def test_select_trainer_class_wide_deep(self):
        from libreco.training.dispatch import select_trainer_class
        cls = select_trainer_class("WideDeep")
        assert cls.__name__ == "WideDeepTrainer"

    def test_select_trainer_class_youtube_retrieval(self):
        from libreco.training.dispatch import select_trainer_class
        cls = select_trainer_class("YouTubeRetrieval")
        assert cls.__name__ == "YoutubeRetrievalTrainer"

    def test_select_trainer_class_non_trainable_raises(self):
        from libreco.training.dispatch import select_trainer_class
        with pytest.raises(ValueError, match="does not use"):
            select_trainer_class("UserCF")


@requires_torch
@requires_tf  # torch_trainer transitively imports TF via trainer → batch → misc → tfops
class TestDispatchTorchTrainer:
    def test_select_trainer_class_torch(self):
        from libreco.training.dispatch import select_trainer_class
        cls = select_trainer_class("NGCF")
        assert cls.__name__ == "TorchTrainer"

    def test_select_trainer_class_graph(self):
        from libreco.training.dispatch import select_trainer_class
        cls = select_trainer_class("GraphSage")
        assert cls.__name__ == "GraphTrainer"


class TestModelSpecSerialization:
    def test_to_dict_roundtrip(self):
        from libreco.utils.registry import spec
        s = spec("DIN")
        d = s.to_dict()
        # Verify it's JSON-serializable
        json_str = json.dumps(d)
        restored = json.loads(json_str)
        assert restored["name"] == "DIN"
        assert restored["has_cross_seq"] is True
        assert restored["schema_version"] == 1

    @requires_ujson
    def test_save_model_spec_writes_json(self):
        """Test save_model_spec from serialization/common.py."""
        from libreco.utils.registry import spec

        with tempfile.TemporaryDirectory() as tmpdir:
            # Mock a minimal model object
            class FakeModel:
                model_name = "SVD"

            from libserving.serialization.common import save_model_spec
            save_model_spec(tmpdir, FakeModel())

            spec_path = os.path.join(tmpdir, "model_spec.json")
            assert os.path.exists(spec_path)
            with open(spec_path) as f:
                data = json.load(f)
            assert data["name"] == "SVD"
            assert data["is_embedding_model"] is True
            assert data["schema_version"] == 1


class TestServingUtils:
    @pytest.fixture(autouse=True)
    def skip_if_no_sanic(self):
        pytest.importorskip("sanic")

    def test_is_user_embed_model(self):
        from libserving.sanic_serving.serving_utils import is_user_embed_model
        assert is_user_embed_model({"user_embed_only": True}) is True
        assert is_user_embed_model({"user_embed_only": False}) is False
        assert is_user_embed_model({}) is False

    def test_has_separate_features(self):
        from libserving.sanic_serving.serving_utils import has_separate_features
        assert has_separate_features({"has_separate_features": True}) is True
        assert has_separate_features({}) is False

    def test_has_cross_seq(self):
        from libserving.sanic_serving.serving_utils import has_cross_seq
        assert has_cross_seq({"has_cross_seq": True}) is True
        assert has_cross_seq({}) is False

    def test_has_sparse_seq(self):
        from libserving.sanic_serving.serving_utils import has_sparse_seq
        assert has_sparse_seq({"has_sparse_seq": True}) is True
        assert has_sparse_seq({}) is False

    def test_supports_sequence(self):
        from libserving.sanic_serving.serving_utils import supports_sequence
        assert supports_sequence({"supports_sequence": True}) is True
        assert supports_sequence({}) is False
