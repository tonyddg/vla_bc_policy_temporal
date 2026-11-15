"""Two-stage architecture and hyperparameter search for Tianyi single-step BC."""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import gc
import math
from pathlib import Path
from typing import Any, Literal, Optional

import lightning.pytorch as pl
import optuna
import torch
import tyro

from vla_bc_policy_temporal.app.get_trainer import get_trainer
from vla_bc_policy_temporal.app.tianyi_experiment import (
    BestMetricRecorder,
    TianyiArchitecture,
    atomic_dump_json,
    build_tianyi_datamodule,
    build_tianyi_policy_from_architecture,
    count_parameters,
    load_json,
    sha256_file,
    split_fingerprint,
)
from vla_bc_policy_temporal.dataset.pi0_lerobot_dataset import get_dataset_dir

SearchMode = Literal["broad", "narrow"]
SEARCH_SCHEMA_VERSION = 2

IMG_OUT_FEAT_CHOICES: dict[str, tuple[int, ...]] = {
    "small": (112, 128, 160),
    "big": (128, 160, 192),
}
DECODER_WIDTH_CHOICES: dict[str, tuple[int, ...]] = {
    "small": (192, 256, 320),
    "big": (256, 320, 384),
}
HEAD_WIDTH_CHOICES = (96, 128, 160, 192)


@dataclass
class OptunaExperimentConfig:
    repo_id: str
    stats_path: Path

    search_mode: SearchMode = "broad"
    split_path: Optional[Path] = None
    base_study_dir: Optional[Path] = None

    output_dir: Path = Path("output/tianyi_two_stage_v2")
    study_name: Optional[str] = None
    n_trials: int = 30
    max_epochs: int = 50

    seed: int = 42
    split_seed: int = 42
    batch_size: int = 256
    num_workers: int = 16
    precision: Literal["32", "bf16-mixed"] = "bf16-mixed"
    gradient_clip_val: float = 2.0
    enable_pruning: bool = True
    enable_progress_bar: bool = False

    root: Optional[Path] = None
    detach_h5_path: Optional[Path] = None
    ep_key: str = "episode_index"
    frame_key: str = "frame_index"
    val_ratio: float = 0.1
    force_resplit: bool = False


def _dataset_dir(config: OptunaExperimentConfig) -> Path:
    if config.root is not None:
        return config.root.expanduser().resolve()
    return get_dataset_dir(config.repo_id, None).resolve()


def _resolve_split_path(config: OptunaExperimentConfig) -> Path:
    if config.split_path is None:
        return _dataset_dir(config) / "meta" / "train_val_split.json"
    if config.split_path.is_absolute():
        return config.split_path.expanduser().resolve()
    return (_dataset_dir(config) / config.split_path).resolve()


def _neighbor_choices(
    values: tuple[int, ...],
    center: int,
) -> list[int]:
    if center not in values:
        raise ValueError(f"{center} is not one of the allowed choices {values}")
    index = values.index(center)
    return list(values[max(0, index - 1):min(len(values), index + 2)])


def _broad_candidates(trial: optuna.Trial) -> dict[str, Any]:
    img_scale = trial.suggest_categorical("img_scale", ["small", "big"])
    observation_horizon = trial.suggest_categorical(
        "observation_horizon", [3, 5]
    )
    # Conditional categorical choices need distinct parameter names because
    # Optuna does not allow one categorical distribution to change its value
    # space between trials.
    img_out_feat = trial.suggest_categorical(
        f"{img_scale}_img_out_feat", IMG_OUT_FEAT_CHOICES[img_scale]
    )
    decoder_width = trial.suggest_categorical(
        f"{img_scale}_decoder_width", DECODER_WIDTH_CHOICES[img_scale]
    )
    head_width = trial.suggest_categorical(
        "head_width", HEAD_WIDTH_CHOICES
    )
    lr = trial.suggest_float("lr", 1e-4, 5e-4, log=True)
    weight_decay = trial.suggest_float(
        "weight_decay", 1e-4, 3e-3, log=True
    )
    dropout = trial.suggest_float("dropout", 0.05, 0.30)
    return {
        "img_scale": img_scale,
        "observation_horizon": int(observation_horizon),
        "img_out_feat": int(img_out_feat),
        "decoder_width": int(decoder_width),
        "head_width": int(head_width),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "dropout": float(dropout),
    }


def _narrow_candidates(
    trial: optuna.Trial,
    base: dict[str, Any],
) -> dict[str, Any]:
    architecture = base["architecture"]
    hyperparameters = base["hyperparameters"]
    img_scale = str(architecture["img_scale"])
    observation_horizon = int(architecture["observation_horizon"])
    img_out_feat = trial.suggest_categorical(
        f"{img_scale}_img_out_feat",
        _neighbor_choices(
            IMG_OUT_FEAT_CHOICES[img_scale],
            int(architecture["img_out_feat"]),
        ),
    )
    decoder_width = trial.suggest_categorical(
        f"{img_scale}_decoder_width",
        _neighbor_choices(
            DECODER_WIDTH_CHOICES[img_scale],
            int(architecture["decoder_width"]),
        ),
    )
    head_width = trial.suggest_categorical(
        "head_width",
        _neighbor_choices(
            HEAD_WIDTH_CHOICES,
            int(architecture["head_width"]),
        ),
    )

    best_lr = float(hyperparameters["lr"])
    lr = trial.suggest_float(
        "lr",
        max(1e-4, best_lr / 2.0),
        min(5e-4, best_lr * 2.0),
        log=True,
    )
    best_weight_decay = float(hyperparameters["weight_decay"])
    weight_decay = trial.suggest_float(
        "weight_decay",
        max(1e-4, best_weight_decay / 4.0),
        min(3e-3, best_weight_decay * 4.0),
        log=True,
    )
    best_dropout = float(hyperparameters["dropout"])
    dropout = trial.suggest_float(
        "dropout",
        max(0.05, best_dropout - 0.08),
        min(0.30, best_dropout + 0.08),
    )
    return {
        "img_scale": img_scale,
        "observation_horizon": observation_horizon,
        "img_out_feat": int(img_out_feat),
        "decoder_width": int(decoder_width),
        "head_width": int(head_width),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "dropout": float(dropout),
    }


def _architecture_from_candidates(values: dict[str, Any]) -> TianyiArchitecture:
    return TianyiArchitecture(
        img_scale=values["img_scale"],
        observation_horizon=int(values["observation_horizon"]),
        img_out_feat=int(values["img_out_feat"]),
        decoder_width=int(values["decoder_width"]),
        head_width=int(values["head_width"]),
    )


def _enqueue_broad_anchors(study: optuna.Study) -> None:
    anchors = [
        {
            "img_scale": "small",
            "observation_horizon": 3,
            "small_img_out_feat": 128,
            "small_decoder_width": 256,
            "head_width": 128,
            "lr": 3e-4,
            "weight_decay": 8e-4,
            "dropout": 0.15,
        },
        {
            "img_scale": "small",
            "observation_horizon": 5,
            "small_img_out_feat": 128,
            "small_decoder_width": 256,
            "head_width": 128,
            "lr": 3e-4,
            "weight_decay": 1e-3,
            "dropout": 0.20,
        },
        {
            "img_scale": "big",
            "observation_horizon": 3,
            "big_img_out_feat": 160,
            "big_decoder_width": 384,
            "head_width": 192,
            "lr": 3e-4,
            "weight_decay": 5e-4,
            "dropout": 0.15,
        },
        {
            "img_scale": "big",
            "observation_horizon": 5,
            "big_img_out_feat": 160,
            "big_decoder_width": 384,
            "head_width": 192,
            "lr": 3e-4,
            "weight_decay": 7e-4,
            "dropout": 0.20,
        },
    ]
    for values in anchors:
        study.enqueue_trial(values)


def _enqueue_narrow_anchors(
    study: optuna.Study,
    base: dict[str, Any],
) -> None:
    architecture = base["architecture"]
    hyperparameters = base["hyperparameters"]
    img_scale = str(architecture["img_scale"])
    img_out_param = f"{img_scale}_img_out_feat"
    decoder_param = f"{img_scale}_decoder_width"
    base_values = {
        img_out_param: int(architecture["img_out_feat"]),
        decoder_param: int(architecture["decoder_width"]),
        "head_width": int(architecture["head_width"]),
        "lr": float(hyperparameters["lr"]),
        "weight_decay": float(hyperparameters["weight_decay"]),
        "dropout": float(hyperparameters["dropout"]),
    }
    candidates = [base_values]

    for field, choices in (
        (img_out_param, IMG_OUT_FEAT_CHOICES[img_scale]),
        (
            decoder_param,
            DECODER_WIDTH_CHOICES[img_scale],
        ),
        ("head_width", HEAD_WIDTH_CHOICES),
    ):
        architecture_field = {
            img_out_param: "img_out_feat",
            decoder_param: "decoder_width",
            "head_width": "head_width",
        }[field]
        current_value = int(architecture[architecture_field])
        neighbors = _neighbor_choices(choices, current_value)
        replacement = next(
            (value for value in neighbors if value != current_value),
            current_value,
        )
        values = dict(base_values)
        values[field] = replacement
        candidates.append(values)

    for values in candidates:
        study.enqueue_trial(values)


def _select_top_trials(
    study: optuna.Study,
    count: int,
) -> list[optuna.trial.FrozenTrial]:
    completed = [
        trial for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE
        and trial.value is not None
        and math.isfinite(float(trial.value))
    ]
    return sorted(completed, key=lambda trial: float(trial.value))[:count]


def _trial_payload(trial: optuna.trial.FrozenTrial) -> dict[str, Any]:
    return {
        "trial": trial.number,
        "value": float(trial.value) if trial.value is not None else None,
        "architecture": trial.user_attrs.get("architecture"),
        "hyperparameters": trial.user_attrs.get("hyperparameters"),
        "best_epoch": trial.user_attrs.get("best_epoch"),
        "best_metrics": trial.user_attrs.get("best_metrics"),
        "param_count": trial.user_attrs.get("param_count"),
        "checkpoint": trial.user_attrs.get("checkpoint"),
        "state": trial.state.name,
    }


def _export_results(
    study: optuna.Study,
    output_dir: Path,
) -> Optional[dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    columns = [
        "trial",
        "state",
        "value",
        "img_scale",
        "observation_horizon",
        "img_out_feat",
        "decoder_width",
        "head_width",
        "lr",
        "weight_decay",
        "dropout",
        "best_epoch",
        "param_count",
        "joint_MAE_macro",
        "base_MAE_macro",
        "checkpoint",
    ]
    with (output_dir / "trial_results.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for trial in study.trials:
            architecture = trial.user_attrs.get("architecture", {})
            hyperparameters = trial.user_attrs.get("hyperparameters", {})
            best_metrics = trial.user_attrs.get("best_metrics", {})
            writer.writerow({
                "trial": trial.number,
                "state": trial.state.name,
                "value": trial.value if trial.value is not None else "",
                "img_scale": architecture.get("img_scale", ""),
                "observation_horizon": architecture.get(
                    "observation_horizon", ""
                ),
                "img_out_feat": architecture.get("img_out_feat", ""),
                "decoder_width": architecture.get("decoder_width", ""),
                "head_width": architecture.get("head_width", ""),
                "lr": hyperparameters.get("lr", ""),
                "weight_decay": hyperparameters.get(
                    "weight_decay", ""
                ),
                "dropout": hyperparameters.get("dropout", ""),
                "best_epoch": trial.user_attrs.get("best_epoch", ""),
                "param_count": trial.user_attrs.get("param_count", ""),
                "joint_MAE_macro": best_metrics.get(
                    "val_joint_MAE_macro", ""
                ),
                "base_MAE_macro": best_metrics.get(
                    "val_base_MAE_macro", ""
                ),
                "checkpoint": trial.user_attrs.get("checkpoint", ""),
            })

    top_trials = _select_top_trials(study, count=5)
    atomic_dump_json(
        output_dir / "top_trials.json",
        [_trial_payload(trial) for trial in top_trials],
    )
    if not top_trials:
        return None

    best = top_trials[0]
    payload = {
        **_trial_payload(best),
        "fixed_settings": study.user_attrs.get("fixed_settings"),
    }
    atomic_dump_json(output_dir / "best_params.json", payload)
    return payload


def _load_narrow_base(config: OptunaExperimentConfig) -> dict[str, Any]:
    if config.base_study_dir is None:
        raise ValueError("narrow search requires --base-study-dir")
    best_path = config.base_study_dir / "best_params.json"
    if not best_path.is_file():
        raise FileNotFoundError(best_path)
    payload = load_json(best_path)
    if not isinstance(payload.get("architecture"), dict):
        raise ValueError(f"{best_path} does not contain an architecture")
    if not isinstance(payload.get("hyperparameters"), dict):
        raise ValueError(f"{best_path} does not contain hyperparameters")
    return payload


def _prepare_split(
    config: OptunaExperimentConfig,
    split_path: Path,
) -> Path:
    """Create or validate the split before fixing study-level metadata."""
    data_module = build_tianyi_datamodule(
        repo_id=config.repo_id,
        split_path=split_path,
        observation_horizon=3,
        batch_size=1,
        num_workers=0,
        val_ratio=config.val_ratio,
        split_seed=config.split_seed,
        root=config.root,
        detach_h5_path=config.detach_h5_path,
        ep_key=config.ep_key,
        frame_key=config.frame_key,
        force_resplit=config.force_resplit,
    )
    data_module.setup(stage="fit")
    if data_module.split_file_path is None:
        raise RuntimeError("DataModule did not resolve a validation split path")
    return data_module.split_file_path


def main(config: OptunaExperimentConfig) -> None:
    if not config.stats_path.is_file():
        raise FileNotFoundError(config.stats_path)
    if config.n_trials < 1:
        raise ValueError("n_trials must be positive")
    if config.max_epochs < 20:
        raise ValueError("max_epochs must be at least 20 for Hyperband")

    split_path = _prepare_split(config, _resolve_split_path(config))
    stats_sha256 = sha256_file(config.stats_path)
    expected_split_fingerprint = split_fingerprint(split_path)
    base_payload = (
        _load_narrow_base(config)
        if config.search_mode == "narrow"
        else None
    )
    if base_payload is not None:
        base_settings = base_payload.get("fixed_settings", {})
        if base_settings.get("repo_id") != config.repo_id:
            raise ValueError("Narrow search repo_id differs from broad search")
        if base_settings.get("stats_sha256") != stats_sha256:
            raise ValueError("Narrow search stats file differs from broad search")
        if base_settings.get("max_epochs") != config.max_epochs:
            raise ValueError("Narrow search max_epochs differs from broad search")
        if base_settings.get("batch_size") != config.batch_size:
            raise ValueError("Narrow search batch_size differs from broad search")
        for key in ("val_ratio", "split_seed", "ep_key", "frame_key"):
            if base_settings.get(key) != getattr(config, key):
                raise ValueError(
                    f"Narrow search {key} differs from broad search"
                )
        if (
            expected_split_fingerprint is not None
            and base_settings.get("split_fingerprint")
            != expected_split_fingerprint
        ):
            raise ValueError(
                "Narrow search validation split differs from broad search"
            )

    study_name = config.study_name or f"tianyi_{config.search_mode}"
    study_dir = config.output_dir / study_name
    study_dir.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision(
        "medium" if config.precision == "bf16-mixed" else "high"
    )

    fixed_settings = {
        "search_schema_version": SEARCH_SCHEMA_VERSION,
        "repo_id": config.repo_id,
        "stats_sha256": stats_sha256,
        "split_path": str(split_path),
        "split_fingerprint": expected_split_fingerprint,
        "search_mode": config.search_mode,
        "loss_type": "l1",
        "action_horizon": 1,
        "image_size": 128,
        "cameras": ["head", "gripper"],
        "traject_horizon": [2, 3],
        "batch_size": config.batch_size,
        "max_epochs": config.max_epochs,
        "precision": config.precision,
        "seed": config.seed,
        "split_seed": config.split_seed,
        "val_ratio": config.val_ratio,
        "ep_key": config.ep_key,
        "frame_key": config.frame_key,
        "base_study_dir": (
            str(config.base_study_dir.expanduser().resolve())
            if config.base_study_dir is not None
            else None
        ),
        "base_trial": (
            int(base_payload["trial"])
            if base_payload is not None
            else None
        ),
        "fixed_img_scale": (
            base_payload["architecture"]["img_scale"]
            if base_payload is not None
            else None
        ),
        "fixed_observation_horizon": (
            int(base_payload["architecture"]["observation_horizon"])
            if base_payload is not None
            else None
        ),
    }
    atomic_dump_json(
        study_dir / "search_settings.json", fixed_settings
    )

    n_startup_trials = 8 if config.search_mode == "broad" else 4
    sampler = optuna.samplers.TPESampler(
        seed=config.seed,
        n_startup_trials=n_startup_trials,
        multivariate=True,
    )
    pruner: optuna.pruners.BasePruner
    if config.enable_pruning:
        pruner = optuna.pruners.HyperbandPruner(
            min_resource=20,
            max_resource=config.max_epochs,
            reduction_factor=3,
        )
    else:
        pruner = optuna.pruners.NopPruner()

    storage = optuna.storages.RDBStorage(
        url=f"sqlite:///{(study_dir / 'study.db').as_posix()}",
        engine_kwargs={"connect_args": {"timeout": 60}},
    )
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        sampler=sampler,
        pruner=pruner,
        direction="minimize",
        load_if_exists=True,
    )
    recorded_settings = study.user_attrs.get("fixed_settings")
    if recorded_settings is not None and recorded_settings != fixed_settings:
        raise ValueError(
            "The existing study has different data/search settings. "
            "Use another --study-name or --output-dir."
        )
    if recorded_settings is None:
        study.set_user_attr("fixed_settings", fixed_settings)
    if not study.trials:
        if config.search_mode == "broad":
            _enqueue_broad_anchors(study)
        else:
            assert base_payload is not None
            _enqueue_narrow_anchors(study, base_payload)

    def objective(trial: optuna.Trial) -> float:
        if config.search_mode == "broad":
            values = _broad_candidates(trial)
        else:
            assert base_payload is not None
            values = _narrow_candidates(trial, base_payload)
        architecture = _architecture_from_candidates(values)
        hyperparameters = {
            "lr": values["lr"],
            "weight_decay": values["weight_decay"],
            "dropout": values["dropout"],
        }

        pl.seed_everything(config.seed, workers=True)
        data_module = policy = trainer = None
        recorder = BestMetricRecorder(monitor="val_MAE_macro")
        try:
            data_module = build_tianyi_datamodule(
                repo_id=config.repo_id,
                split_path=split_path,
                observation_horizon=architecture.observation_horizon,
                batch_size=config.batch_size,
                num_workers=config.num_workers,
                val_ratio=config.val_ratio,
                split_seed=config.split_seed,
                root=config.root,
                detach_h5_path=config.detach_h5_path,
                ep_key=config.ep_key,
                frame_key=config.frame_key,
                force_resplit=config.force_resplit,
            )
            policy = build_tianyi_policy_from_architecture(
                data_module=data_module,
                architecture=architecture,
                stats_path=config.stats_path,
                lr=float(values["lr"]),
                weight_decay=float(values["weight_decay"]),
                decoder_dropout=float(values["dropout"]),
                head_dropout=float(values["dropout"]) / 2.0,
            )
            trainer = get_trainer(
                f"trial_{trial.number:03d}",
                max_epochs=config.max_epochs,
                save_every_n_epochs=None,
                save_top_k=1,
                precision=config.precision,
                key_metrics_name="MAE_macro_best",
                patience=None,
                gradient_clip_val=config.gradient_clip_val,
                optuna_trial=trial,
                log_dir=str(study_dir / "trials"),
                extra_callbacks=[recorder],
                enable_progress_bar=config.enable_progress_bar,
            )
            trainer.fit(policy, datamodule=data_module)

            from optuna_integration import PyTorchLightningPruningCallback
            for callback in trainer.callbacks:
                if isinstance(callback, PyTorchLightningPruningCallback):
                    callback.check_pruned()
            if not math.isfinite(recorder.best_value):
                raise RuntimeError(
                    "Trial finished without a finite val_MAE_macro"
                )

            checkpoint = next(
                (
                    callback.best_model_path
                    for callback in trainer.checkpoint_callbacks
                    if callback.best_model_path
                ),
                "",
            )
            trial.set_user_attr("architecture", asdict(architecture))
            trial.set_user_attr("hyperparameters", hyperparameters)
            trial.set_user_attr("best_epoch", recorder.best_epoch)
            trial.set_user_attr("best_metrics", recorder.best_metrics)
            trial.set_user_attr("param_count", count_parameters(policy))
            trial.set_user_attr("checkpoint", checkpoint)
            return recorder.best_value
        finally:
            if trainer is not None and trainer.logger is not None:
                trainer.logger.finalize("success")
            del policy, data_module, trainer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def on_trial_finish(
        study: optuna.Study,
        trial: optuna.trial.FrozenTrial,
    ) -> None:
        _export_results(study, study_dir)
        print(
            f"Trial {trial.number} {trial.state.name}: "
            f"value={trial.value}, "
            f"architecture={trial.user_attrs.get('architecture')}"
        )

    print(
        f"Search mode: {config.search_mode}\n"
        f"Trials: {config.n_trials}, max_epochs={config.max_epochs}\n"
        f"Fixed: L1, single-step, 128x128, two cameras\n"
        f"Study: {study_dir / 'study.db'}"
    )
    try:
        study.optimize(
            objective,
            n_trials=config.n_trials,
            n_jobs=1,
            callbacks=[on_trial_finish],
            gc_after_trial=True,
        )
    finally:
        best = _export_results(study, study_dir)
        if best is not None:
            print(
                f"Best trial {best['trial']}: "
                f"val_MAE_macro={best['value']:.6f}, "
                f"architecture={best['architecture']}, "
                f"hyperparameters={best['hyperparameters']}"
            )
            print(f"Best params: {study_dir / 'best_params.json'}")
            print(f"Checkpoint: {best.get('checkpoint')}")


if __name__ == "__main__":
    config = tyro.cli(OptunaExperimentConfig)
    main(config)
