from ..utils.registry import spec


def _get_tf_trainer_cls(hint):
    """Lazy-import TF trainers only when needed."""
    from .tf_trainer import TensorFlowTrainer, WideDeepTrainer, YoutubeRetrievalTrainer

    _TF_TRAINERS = {
        "default": TensorFlowTrainer,
        "wide_deep": WideDeepTrainer,
        "youtube_retrieval": YoutubeRetrievalTrainer,
    }
    return _TF_TRAINERS[hint]


def _get_torch_trainer_cls(hint):
    """Lazy-import Torch trainers only when needed."""
    from .torch_trainer import GraphTrainer, TorchTrainer

    _TORCH_TRAINERS = {
        "default": TorchTrainer,
        "graph": GraphTrainer,
    }
    return _TORCH_TRAINERS[hint]


def select_trainer_class(model_name):
    """Return the trainer class for the given model name (no instantiation)."""
    s = spec(model_name)
    if s.backend == "tf":
        return _get_tf_trainer_cls(s.trainer_class_hint)
    elif s.backend == "torch":
        return _get_torch_trainer_cls(s.trainer_class_hint)
    else:
        raise ValueError(
            f"Model {model_name!r} (backend={s.backend!r}) does not use "
            f"a TF or Torch trainer."
        )


def get_trainer(model):
    train_params = {
        "model": model,
        "task": model.task,
        "loss_type": model.loss_type,
        "n_epochs": model.n_epochs,
        "lr": model.lr,
        "lr_decay": model.lr_decay,
        "epsilon": model.epsilon,
        "batch_size": model.batch_size,
        "sampler": model.sampler,
        "num_neg": model.__dict__.get("num_neg"),
    }

    s = spec(model.model_name)
    if s.backend == "tf":
        if s.trainer_class_hint == "youtube_retrieval":
            train_params["num_sampled_per_batch"] = model.num_sampled_per_batch
        trainer_cls = _get_tf_trainer_cls(s.trainer_class_hint)
        return trainer_cls(**train_params)
    else:
        train_params.update(
            {
                "amsgrad": model.amsgrad,
                "reg": model.reg,
                "margin": model.margin,
                "device": model.device,
            }
        )
        trainer_cls = _get_torch_trainer_cls(s.trainer_class_hint)
        return trainer_cls(**train_params)
