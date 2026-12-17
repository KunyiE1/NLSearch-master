from pathlib import Path
from typing import Dict, Optional

import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, WandbLogger
from torch.utils.data import DataLoader, RandomSampler, default_collate, Subset
from torch.utils.data.distributed import DistributedSampler

from nlsearch.psm.dataset import PairTablePSMDataset, PositivePairPSMDataset



def collate_batch(batch):
    return default_collate(batch)


class DistributedReplacementSampler(torch.utils.data.Sampler[int]):
    def __init__(self, dataset, num_samples: int, num_replicas: int, rank: int, seed: int = 42) -> None:
        self.dataset = dataset
        self.num_samples = int(num_samples)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        self.epoch = 0
        self.samples_per_replica = (self.num_samples + self.num_replicas - 1) // self.num_replicas
        self.total_size = self.samples_per_replica * self.num_replicas

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        indices = torch.randint(len(self.dataset), (self.total_size,), generator=generator).tolist()
        start = self.rank * self.samples_per_replica
        end = start + self.samples_per_replica
        return iter(indices[start:end])

    def __len__(self) -> int:
        return self.samples_per_replica

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)


class PSMDataModule(pl.LightningDataModule):
    def __init__(
        self,
        data_path: str,
        train_pairs: str,
        val_pairs: Optional[str],
        meta_params: Dict,
        train_params: Dict,
        batch_size: int,
        n_workers: int,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.data_path = str(Path(data_path).resolve())
        self.train_pairs = str(Path(train_pairs).resolve())
        self.val_pairs = None if val_pairs is None else str(Path(val_pairs).resolve())
        self.meta_params = meta_params
        self.train_params = dict(train_params)
        self.batch_size = int(batch_size)
        self.n_workers = int(n_workers)
        self.seed = int(seed)
        self.cache_path = self.train_params.get("cache_path")
        self.rebuild_cache = bool(self.train_params.get("rebuild_cache", False))
        self.epoch_samples = self.train_params.get("epoch_samples")
        self.val_samples = self.train_params.get("val_samples")
        self.train_dataset = None
        self.val_dataset = None
        self.val_subset = None

    def prepare_data(self) -> None:
        PositivePairPSMDataset(
            self.data_path,
            self.meta_params,
            cache_backend="lmdb",
            cache_path=self.cache_path,
            rebuild_cache=self.rebuild_cache,
        )
        PairTablePSMDataset(
            pair_table_path=self.train_pairs,
            mgf_path=self.data_path,
            config=self.meta_params,
            cache_backend="lmdb",
            cache_path=self.cache_path,
            rebuild_cache=self.rebuild_cache,
        )
        if self.val_pairs is not None:
            PairTablePSMDataset(
                pair_table_path=self.val_pairs,
                mgf_path=self.data_path,
                config=self.meta_params,
                cache_backend="lmdb",
                cache_path=self._resolve_val_cache_path(),
                rebuild_cache=self.rebuild_cache,
            )

    def setup(self, stage: Optional[str] = None) -> None:
        if stage in (None, "fit") and self.train_dataset is None:
            self.train_dataset = PairTablePSMDataset(
                pair_table_path=self.train_pairs,
                mgf_path=self.data_path,
                config=self.meta_params,
                cache_backend="lmdb",
                cache_path=self.cache_path,
                rebuild_cache=False,
            )
        if stage in (None, "fit", "validate") and self.val_pairs is not None and self.val_dataset is None:
            self.val_dataset = PairTablePSMDataset(
                pair_table_path=self.val_pairs,
                mgf_path=self.data_path,
                config=self.meta_params,
                cache_backend="lmdb",
                cache_path=self._resolve_val_cache_path(),
                rebuild_cache=False,
            )
            if self.val_samples is not None and self.val_subset is None:
                val_count = min(int(self.val_samples), len(self.val_dataset))
                generator = torch.Generator().manual_seed(self.seed)
                indices = torch.randperm(len(self.val_dataset), generator=generator)[:val_count].tolist()
                self.val_subset = Subset(self.val_dataset, indices)

    def train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise RuntimeError("train_dataset is not initialized")
        sampler = self._build_train_sampler()
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=sampler is None,
            sampler=sampler,
            num_workers=self.n_workers,
            pin_memory=torch.cuda.is_available(),
        )

    def val_dataloader(self) -> DataLoader:
        dataset = self.val_subset if self.val_subset is not None else self.val_dataset
        if dataset is None:
            raise RuntimeError("val_dataset is not initialized")
        sampler = self._build_val_sampler(dataset)
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            sampler=sampler,
            num_workers=self.n_workers,
            pin_memory=torch.cuda.is_available(),
        )

    def _build_train_sampler(self):
        world_size = self.trainer.world_size if self.trainer is not None else 1
        global_rank = self.trainer.global_rank if self.trainer is not None else 0
        if self.epoch_samples is not None:
            if world_size > 1:
                return DistributedReplacementSampler(
                    self.train_dataset,
                    num_samples=int(self.epoch_samples),
                    num_replicas=world_size,
                    rank=global_rank,
                    seed=self.seed,
                )
            return RandomSampler(self.train_dataset, replacement=True, num_samples=int(self.epoch_samples))
        if world_size > 1:
            return DistributedSampler(self.train_dataset, num_replicas=world_size, rank=global_rank, shuffle=True)
        return None

    def _build_val_sampler(self, dataset):
        world_size = self.trainer.world_size if self.trainer is not None else 1
        global_rank = self.trainer.global_rank if self.trainer is not None else 0

        if world_size > 1 and dataset is not None:
            return DistributedSampler(dataset, num_replicas=world_size, rank=global_rank, shuffle=False)
        return None

    def _resolve_val_cache_path(self):
        if self.cache_path is None:
            return str(Path(self.data_path).resolve().with_suffix(".lmdb"))
        return str(Path(self.cache_path).resolve())


def resolve_checkpoint_dir(config_path: str, checkpoint_dir: Optional[str]) -> Path:
    checkpoint_value = checkpoint_dir or "checkpoints"
    checkpoint_path = Path(checkpoint_value)
    if not checkpoint_path.is_absolute():
        checkpoint_path = Path(config_path).resolve().parent.parent / checkpoint_path
    checkpoint_path.mkdir(parents=True, exist_ok=True)
    return checkpoint_path


def resolve_devices(devices_value):
    if devices_value in (None, "auto"):
        return devices_value
    if isinstance(devices_value, int):
        return devices_value
    if isinstance(devices_value, str):
        stripped = devices_value.strip()
        if stripped.isdigit():
            return int(stripped)
        return stripped
    return devices_value


def create_datamodule(
    data_path: str,
    train_pairs: str,
    val_pairs: Optional[str],
    meta_params: Dict,
    train_params: Dict,
) -> PSMDataModule:
    return PSMDataModule(
        data_path=data_path,
        train_pairs=train_pairs,
        val_pairs=val_pairs,
        meta_params=meta_params,
        train_params=train_params,
        batch_size=int(train_params.get("batch_size", 16)),
        n_workers=int(train_params.get("n_workers", 0)),
        seed=int(train_params.get("seed", 42)),
    )


def create_callbacks(train_params: Dict, checkpoint_dir: Path):
    callbacks = [
        LearningRateMonitor(logging_interval="step"),
        ModelCheckpoint(
            dirpath=str(checkpoint_dir),
            filename="best-epoch={epoch:02d}-step={step}-val_acc={val_epoch/accuracy:.6f}",
            monitor="val_epoch/accuracy",
            mode="max",
            save_top_k=int(train_params.get("keep_best_checkpoints", 3)),
            save_last=True,
            auto_insert_metric_name=False,
        ),
    ]

    save_every_n_steps = int(train_params.get("save_every_n_steps", 0))
    keep_step_checkpoints = int(train_params.get("keep_step_checkpoints", 5))
    if save_every_n_steps > 0 and keep_step_checkpoints > 0:
        callbacks.append(
            ModelCheckpoint(
                dirpath=str(checkpoint_dir),
                filename="step-{step}",
                monitor="step",
                mode="max",
                save_top_k=keep_step_checkpoints,
                every_n_train_steps=save_every_n_steps,
                auto_insert_metric_name=False,
            )
        )

    if train_params.get("early_stopping", False):
        callbacks.append(
            EarlyStopping(
                monitor="val_epoch/accuracy",
                mode="max",
                patience=int(train_params.get("early_stopping_patience", 5)),
                min_delta=float(train_params.get("early_stopping_min_delta", 0.0)),
            )
        )

    return callbacks


def create_logger(train_params: Dict, checkpoint_dir: Path):
    loggers = []
    local_logger = train_params.get("local_logger", "csv")
    run_name = train_params.get("wandb_run_name") or train_params.get("run_name") or "psm_cnn"
    project_name = train_params.get("project_name", "NLSearch")
    wandb_run_id = train_params.get("wandb_run_id")
    log_root = checkpoint_dir.parent / "logs"

    if local_logger == "csv":
        loggers.append(CSVLogger(save_dir=str(log_root), name=run_name))
    if train_params.get("wandb", False):
        wandb_kwargs = {
            "project": train_params.get("wandb_project", project_name),
            "name": train_params.get("wandb_run_name") or run_name,
            "save_dir": str(log_root),
        }
        if wandb_run_id not in (None, "", "null"):
            wandb_kwargs["id"] = str(wandb_run_id)
            wandb_kwargs["resume"] = "allow"
        loggers.append(WandbLogger(**wandb_kwargs))

    if not loggers:
        return False
    if len(loggers) == 1:
        return loggers[0]
    return loggers


def create_trainer(train_params: Dict, checkpoint_dir: Path) -> pl.Trainer:
    return pl.Trainer(
        default_root_dir=str(checkpoint_dir.parent),
        accelerator=train_params.get("accelerator", "auto"),
        devices=resolve_devices(train_params.get("devices", 1)),
        strategy=train_params.get("strategy", "auto"),
        precision=train_params.get("precision", "16-mixed"),
        max_epochs=int(train_params.get("n_epochs", 1)),
        accumulate_grad_batches=int(train_params.get("accumulate_grad_batches", 1)),
        callbacks=create_callbacks(train_params, checkpoint_dir),
        logger=create_logger(train_params, checkpoint_dir),
        log_every_n_steps=1,
        deterministic=bool(train_params.get("deterministic", False)),
        use_distributed_sampler=False,
        num_sanity_val_steps=0,
    )
