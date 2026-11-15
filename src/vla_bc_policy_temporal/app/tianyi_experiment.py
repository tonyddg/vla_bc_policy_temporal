"""Shared construction and reporting utilities for Tianyi single-step BC."""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Optional

import lightning.pytorch as pl
import torch

from vla_bc_policy_temporal.dataset.camera_config import TianyiCameraConfig
from vla_bc_policy_temporal.dataset.pi0_lerobot_datamodule import (
    Pi0LeRobotDataModule,
)
from vla_bc_policy_temporal.dataset.pi0_lerobot_dataset import (
    Pi0LeRobotDatasetConfig,
)
from vla_bc_policy_temporal.policy.bc_policy import BCPolicy

StructureName = Literal["small", "big"]

@dataclass(frozen=True)
class StructureCapacity:
    feat_channels: tuple[int, int, int, int, int]
    img_backbone_out: int


STRUCTURE_CAPACITY: dict[str, StructureCapacity] = {
    "small": StructureCapacity(
        feat_channels=(32, 32, 64, 128, 256),
        img_backbone_out=256,
    ),
    "big": StructureCapacity(
        feat_channels=(48, 48, 96, 192, 384),
        img_backbone_out=384,
    ),
}

VEC_OBS_KEYS = ("qpos", "gripper_openness", "odom_rel")


@dataclass(frozen=True)
class TianyiArchitecture:
    img_scale: StructureName
    observation_horizon: int
    img_out_feat: int
    decoder_width: int
    head_width: int


def build_tianyi_datamodule(
    *,
    repo_id: str,
    split_path: Optional[Path],
    observation_horizon: int,
    is_split_val: bool = True,
    batch_size: int = 256,
    num_workers: int = 16,
    val_ratio: float = 0.1,
    split_seed: int = 42,
    root: Optional[Path] = None,
    detach_h5_path: Optional[Path] = None,
    ep_key: str = "episode_index",
    frame_key: str = "frame_index",
    force_resplit: bool = False,
    debug_config: bool = False,
) -> Pi0LeRobotDataModule:
    if observation_horizon not in (3, 5):
        raise ValueError("observation_horizon must be 3 or 5")

    dataset_config = Pi0LeRobotDatasetConfig(
        camera_config_dict=TianyiCameraConfig,
        vec_obs_keys=list(VEC_OBS_KEYS),
        observation_horizon=observation_horizon,
        padding_obs_zero_keys=["odom_rel"],
        action_horizon=1,
        traject_horizon=(2, 3),
        ep_key=ep_key,
        frame_key=frame_key,
    )
    return Pi0LeRobotDataModule(
        repo_id=repo_id,
        root=root,
        dataset_config=dataset_config.to_dict(),
        batch_size=batch_size,
        num_workers=num_workers,
        is_split_val=is_split_val,
        val_ratio=val_ratio,
        seed=split_seed,
        detach_h5_path=detach_h5_path,
        debug_config=debug_config,
        split_path=split_path,
        force_resplit=force_resplit,
    )


def build_tianyi_policy_from_architecture(
    *,
    data_module: Pi0LeRobotDataModule,
    architecture: TianyiArchitecture,
    stats_path: Path,
    lr: float,
    weight_decay: float,
    decoder_dropout: float,
    head_dropout: float,
) -> BCPolicy:
    if architecture.img_scale not in STRUCTURE_CAPACITY:
        raise ValueError(f"Unknown image scale: {architecture.img_scale!r}")
    if architecture.observation_horizon != data_module.observation_horizon:
        raise ValueError(
            "Architecture observation_horizon does not match DataModule: "
            f"{architecture.observation_horizon} != "
            f"{data_module.observation_horizon}"
        )
    if not 0.0 <= decoder_dropout < 1.0:
        raise ValueError("decoder_dropout must be in [0, 1)")
    if not 0.0 <= head_dropout < 1.0:
        raise ValueError("head_dropout must be in [0, 1)")
    if architecture.img_out_feat <= 0:
        raise ValueError("img_out_feat must be positive")
    if architecture.decoder_width <= 0 or architecture.head_width <= 0:
        raise ValueError("decoder_width and head_width must be positive")

    capacity = STRUCTURE_CAPACITY[architecture.img_scale]
    feat_channels = list(capacity.feat_channels)
    img_backbone_out = capacity.img_backbone_out
    img_out_feat = architecture.img_out_feat
    decoder_width = architecture.decoder_width
    head_width = architecture.head_width

    extractor_kwargs = dict(
        img_backbone_cfg={
            "head": (
                "resnet",
                {
                    "block_repeat": [2, 2, 2, 1],
                    "feat_channels": feat_channels,
                },
                img_backbone_out,
            ),
            "gripper": (
                "resnet",
                {
                    "block_repeat": [2, 2, 2, 1],
                    "feat_channels": feat_channels,
                },
                img_backbone_out,
            ),
        },
        img_out_feat={
            "head": img_out_feat,
            "gripper": img_out_feat,
        },
        img_use_key=["head", "gripper"],
        vec_use_key=VEC_OBS_KEYS,
        vec_feat_encoder_type="res_mlp",
        vec_feat_encoder_kwargs=dict(
            hidden_dim=128,
            num_blocks=1,
            expansion=2,
            is_output_proj=False,
        ),
        vec_temproal_encoder_type="mlp",
        vec_temproal_encoder_kwargs=dict(
            out_dim=128,
            mlp_type="res_mlp",
            mlp_kwargs=dict(
                hidden_dim=128,
                num_blocks=1,
                expansion=2,
                is_output_proj=False,
            ),
        ),
        vec_out_feat=None,
        traj_feat_encoder_type="res_mlp",
        traj_feat_encoder_kwargs=dict(
            hidden_dim=128,
            num_blocks=1,
            expansion=2,
            is_output_proj=False,
        ),
        traj_temproal_encoder_type="cnn",
        traj_temproal_encoder_kwargs={
            "out_dim": 128,
            "hidden_dim": 128,
            "num_blocks": 1,
            "kernel_size": 3,
        },
        traj_out_feat=None,
    )

    return BCPolicy(
        extractor_type="cur_img_temp_vec_traj",
        extractor_kwargs=extractor_kwargs,
        decoder_type="res_mlp",
        decoder_kwargs=dict(
            num_out_feats=decoder_width,
            hidden_dim=decoder_width,
            num_blocks=2,
            expansion=2,
            dropout_rate=decoder_dropout,
            is_output_proj=False,
        ),
        head_type="multi",
        head_kwargs=dict(
            head_decoder_config={
                "joint": (
                    (0, 7),
                    dict(mlp_layers=[head_width], dropout_rate=head_dropout),
                ),
                "base": (
                    (7, 9),
                    dict(mlp_layers=[head_width], dropout_rate=head_dropout),
                ),
            },
        ),
        action_group={
            "joint": (0, 7),
            "base": (7, 9),
        },
        multi_head_weight={
            "joint": 1.0,
            "base": 2.0,
        },
        data_module=data_module,
        stats_path=stats_path,
        image_method="none",
        vector_method="standard",
        action_method="minmax",
        traject_method="standard",
        loss_type="l1",
        key_metrics="MAE",
        lr=lr,
        lr_schedule_type="warmup_cos",
        lr_schedule_kwargs=dict(
            warmup_steps_ratio=0.05,
            min_lr_ratio=0.01,
        ),
        weight_decay=weight_decay,
    )


class BestMetricRecorder(pl.Callback):
    """Keep the best epoch and its group metrics after Trainer.fit()."""

    def __init__(self, monitor: str = "val_MAE_macro") -> None:
        super().__init__()
        self.monitor = monitor
        self.best_value = math.inf
        self.best_epoch = -1
        self.best_metrics: dict[str, float] = {}
        self.history: list[dict[str, float | int]] = []

    def on_validation_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
    ) -> None:
        if trainer.sanity_checking:
            return
        metric = trainer.callback_metrics.get(self.monitor)
        if metric is None:
            return

        value = float(metric.detach().to(device="cpu"))
        epoch = int(trainer.current_epoch)
        self.history.append({"epoch": epoch, "value": value})
        if not math.isfinite(value) or value >= self.best_value:
            return

        self.best_value = value
        self.best_epoch = epoch
        self.best_metrics = {
            key: float(val.detach().to(device="cpu"))
            for key, val in trainer.callback_metrics.items()
            if key.startswith("val_") and key.endswith("_macro")
        }


def count_parameters(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_fingerprint(path: Optional[Path]) -> Optional[str]:
    if path is None or not path.exists():
        return None
    with path.open("r", encoding="utf-8") as file:
        manifest = json.load(file)
    fingerprint = manifest.get("episode_fingerprint")
    if isinstance(fingerprint, str):
        return fingerprint
    return sha256_file(path)


def atomic_dump_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary_name = file.name
            json.dump(payload, file, indent=2, ensure_ascii=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_name, path)
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload
