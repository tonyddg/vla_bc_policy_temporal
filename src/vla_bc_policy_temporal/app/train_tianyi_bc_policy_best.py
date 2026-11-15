"""Train the selected Tianyi single-step policy configuration."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Literal, Optional

import lightning.pytorch as pl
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
    sha256_file,
    split_fingerprint,
)


@dataclass
class BestTrainingConfig:
    repo_id: str = "tianyi_pick_place"
    stats_path: Path = Path("output/asset/tianyi_pick_place.yaml")
    split_path: Optional[Path] = None

    seed: int = 42
    split_seed: int = 42
    val_ratio: float = 0.1
    root: Optional[Path] = None
    detach_h5_path: Optional[Path] = None
    ep_key: str = "episode_index"
    frame_key: str = "frame_index"
    force_resplit: bool = False

    # Values from the selected narrow-search trial 23.
    observation_horizon: int = 5
    img_out_feat: int = 112
    decoder_width: int = 192
    head_width: int = 96
    lr: float = 4.775651100968136e-4
    weight_decay: float = 5.372383102709412e-4
    decoder_dropout: float = 0.05197972239284605
    head_dropout: float = 0.025989861196423024

    batch_size: int = 256
    num_workers: int = 16
    max_epochs: int = 50
    patience: Optional[int] = None
    precision: Literal["32", "bf16-mixed"] = "bf16-mixed"
    gradient_clip_val: float = 2.0

    save_every_n_epochs: Optional[int] = 5
    save_top_k: int = 5
    output_dir: Path = Path("output/tianyi_best")
    exp_name: Optional[str] = None
    enable_progress_bar: bool = True


def main(config: BestTrainingConfig) -> None:
    if not config.stats_path.is_file():
        raise FileNotFoundError(config.stats_path)
    if config.observation_horizon not in (3, 5):
        raise ValueError("observation_horizon must be 3 or 5")

    exp_name = config.exp_name or (
        f"best_small_h{config.observation_horizon}_seed{config.seed}"
    )
    run_dir = config.output_dir / exp_name
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.set_float32_matmul_precision(
        "medium" if config.precision == "bf16-mixed" else "highest"
    )
    pl.seed_everything(config.seed, workers=True)

    architecture = TianyiArchitecture(
        img_scale="small",
        observation_horizon=config.observation_horizon,
        img_out_feat=config.img_out_feat,
        decoder_width=config.decoder_width,
        head_width=config.head_width,
    )
    data_module = build_tianyi_datamodule(
        repo_id=config.repo_id,
        split_path=config.split_path,
        observation_horizon=config.observation_horizon,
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
        lr=config.lr,
        weight_decay=config.weight_decay,
        decoder_dropout=config.decoder_dropout,
        head_dropout=config.head_dropout,
    )
    recorder = BestMetricRecorder(monitor="val_MAE_macro")
    trainer = get_trainer(
        exp_name,
        max_epochs=config.max_epochs,
        save_every_n_epochs=config.save_every_n_epochs,
        save_top_k=config.save_top_k,
        precision=config.precision,
        key_metrics_name="MAE_macro",
        patience=config.patience,
        gradient_clip_val=config.gradient_clip_val,
        log_dir=str(config.output_dir),
        extra_callbacks=[recorder],
        enable_progress_bar=config.enable_progress_bar,
    )

    parameter_count = count_parameters(policy)
    print(
        f"Training selected policy: parameters={parameter_count:,}, "
        f"precision={config.precision}, seed={config.seed}"
    )
    trainer.fit(policy, datamodule=data_module)

    if not math.isfinite(recorder.best_value):
        raise RuntimeError("Training finished without a finite val_MAE_macro")

    resolved_split = data_module.split_file_path
    if resolved_split is None:
        raise RuntimeError("DataModule did not resolve a validation split path")
    best_checkpoint = next(
        (
            callback.best_model_path
            for callback in trainer.checkpoint_callbacks
            if callback.save_last and callback.best_model_path
        ),
        "",
    )
    result = {
        "repo_id": config.repo_id,
        "stats_path": str(config.stats_path.expanduser().resolve()),
        "stats_sha256": sha256_file(config.stats_path),
        "split_path": str(resolved_split.expanduser().resolve()),
        "split_fingerprint": split_fingerprint(resolved_split),
        "seed": config.seed,
        "split_seed": config.split_seed,
        "precision": config.precision,
        "architecture": {
            "img_scale": architecture.img_scale,
            "observation_horizon": architecture.observation_horizon,
            "img_out_feat": architecture.img_out_feat,
            "decoder_width": architecture.decoder_width,
            "head_width": architecture.head_width,
        },
        "training": {
            "loss_type": "l1",
            "lr": config.lr,
            "weight_decay": config.weight_decay,
            "decoder_dropout": config.decoder_dropout,
            "head_dropout": config.head_dropout,
            "batch_size": config.batch_size,
            "max_epochs": config.max_epochs,
            "patience": config.patience,
            "gradient_clip_val": config.gradient_clip_val,
            "save_every_n_epochs": config.save_every_n_epochs,
        },
        "param_count": parameter_count,
        "best_val_MAE_macro": recorder.best_value,
        "best_epoch": recorder.best_epoch,
        "best_metrics": recorder.best_metrics,
        "best_checkpoint": best_checkpoint,
        "val_history": recorder.history,
    }
    result_path = run_dir / "result.json"
    atomic_dump_json(result_path, result)
    print(f"Result: {result_path}")
    print(f"Best checkpoint: {best_checkpoint}")
    print(
        f"Best val_MAE_macro={recorder.best_value:.6f} "
        f"at epoch={recorder.best_epoch}"
    )


if __name__ == "__main__":
    config = tyro.cli(BestTrainingConfig)
    main(config)
