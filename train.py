import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import lightning.pytorch as pl
import torch
import yaml

ROOT = Path(__file__).resolve().parent

from nlsearch.psm.model import NLSearchModel
from nlsearch.psm.runner import create_datamodule, create_trainer, resolve_checkpoint_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the NLSearch scoring model on spectrum–peptide pairs."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", help="Training MGF or existing spectrum cache")
    source.add_argument("--massnet-dir", help="Formal export: verify the manifest, stream-build/reuse LMDBs, then train")
    source.add_argument("--cache-dir", help="Read only existing spectra.lmdb, train_pairs.lmdb and val_pairs.lmdb (no MGF/TSV or rebuild).")
    parser.add_argument("--train-pairs")
    parser.add_argument("--val-pairs", default=None)
    parser.add_argument("--config", default=str(ROOT / "config" / "model.yaml"))
    parser.add_argument("--resume", default=None)
    parser.add_argument("--full-val", action="store_true",
                        help="Evaluate all validation pairs. This runtime override leaves the LMDB build config unchanged.")
    parser.add_argument("--checkpoint-dir", default=None, help="Override checkpoint directory for this training run")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--n-workers", type=int, default=None)
    parser.add_argument("--n-epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--devices", default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--lmdb-map-gib", type=int,
                        help="Per-cache write limit in GiB (MassNet: grow to this limit, default 512; "
                             "--data: fixed initial map, old default if omitted)")
    args = parser.parse_args()
    if args.cache_dir and (args.train_pairs is not None or args.val_pairs is not None or args.lmdb_map_gib is not None):
        parser.error("--cache-dir uses three prebuilt LMDBs and takes no table or map size arguments.")
    if args.massnet_dir and (args.train_pairs is not None or args.val_pairs is not None):
        parser.error("--massnet-dir supplies its own train/val tables; do not pass --train-pairs or --val-pairs")
    if args.data and not args.train_pairs:
        parser.error("--data requires --train-pairs")
    if args.lmdb_map_gib is not None and not (1 <= args.lmdb_map_gib <= sys.maxsize // 1024**3):
        parser.error("--lmdb-map-gib must be positive and fit this Python process's address space")
    return args


def move_tensors(batch, device):
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def run_smoke_test(datamodule, model: NLSearchModel) -> None:
    datamodule.setup("fit")
    # Do not materialize the production sampler's millions of replacement
    # indices merely to fetch one diagnostic batch.
    datamodule.epoch_samples = datamodule.batch_size
    batch = next(iter(datamodule.train_dataloader()))
    print("[smoke] loaded one real LMDB batch", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).train()
    batch = move_tensors(batch, device)
    print(f"[smoke] moved model and batch to {device}", flush=True)
    batch = model.prepare_batch(batch)
    print("[smoke] built normalized peaks and NLSearch ion hypotheses", flush=True)
    metrics = model._shared_step(batch)
    print("[smoke] completed forward and loss", flush=True)
    metrics["loss"].backward()
    print("[smoke] completed backward", flush=True)

    print(f"[smoke] device={device}")
    print(f"[smoke] batch={batch['label'].shape[0]}")
    print(f"[smoke] theoretical_mz={tuple(batch['theoretical_mz'].shape)}")
    print(f"[smoke] ion_mask={tuple(batch['ion_mask'].shape)}")
    print(f"[smoke] cleavage_mask={tuple(batch['cleavage_mask'].shape)}")
    print(f"[smoke] loss={float(metrics['loss'].detach()):.6f}")
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and parameter.grad is None:
            raise RuntimeError(f"Parameter did not receive a gradient: {name}")
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            raise RuntimeError(f"Non-finite gradient: {name}")
    print("[smoke] forward/backward and all gradients are finite")


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    meta_params = dict(config["Meta"])
    model_params = dict(config["Model"]["params"])
    train_params = dict(config.get("Train", {}))
    if args.full_val:
        train_params["val_samples"] = None
        print("[validation] full validation set (no pair sampling)", flush=True)

    if args.cache_dir:
        if train_params.get("rebuild_cache") or train_params.get("cache_path"):
            raise ValueError("--cache-dir forbids cache rebuilding and alternative cache paths.")
        from nlsearch.psm.existing_massnet_caches import existing_caches
        args.data, args.train_pairs, args.val_pairs = existing_caches(args.cache_dir, meta_params)
    elif args.massnet_dir:
        from nlsearch.psm.build_massnet_training_lmdb import main as build_caches, NAMES
        dataset = Path(args.massnet_dir).resolve(strict=True)
        if train_params.get("rebuild_cache") or train_params.get("cache_path"):
            raise ValueError("--massnet-dir requires Train.rebuild_cache=false and Train.cache_path=null")
        # Start one Python process for the initial build; do not race ranks launched
        # independently by torchrun/srun against the same destination. The packaged
        # default is single-GPU; Lightning-launched workers may reuse finished caches.
        launched_tasks = max(int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("SLURM_NTASKS", "1"))
                             if "SLURM_PROCID" in os.environ else 1)
        if launched_tasks > 1 and not all(
                (dataset / Path(n).with_suffix(".lmdb")).is_file() for n in NAMES):
            raise ValueError("First prepare the caches from one process, not concurrent distributed ranks.")
        build_caches(["--data-dir", str(dataset), "--config", str(Path(args.config).resolve()),
                      "--max-map-gib", str(args.lmdb_map_gib or 512), "--verify-sha256", "--reuse-complete"])
        args.data, args.train_pairs, args.val_pairs = (str(dataset / n) for n in NAMES)
    elif args.lmdb_map_gib is not None:
        meta_params["lmdb_write_map_bytes"] = args.lmdb_map_gib * 1024**3

    for arg_name, config_name in (
        ("batch_size", "batch_size"),
        ("n_workers", "n_workers"),
        ("n_epochs", "n_epochs"),
        ("lr", "lr"),
        ("devices", "devices"),
        ("checkpoint_dir", "checkpoint_dir"),
    ):
        value = getattr(args, arg_name)
        if value is not None:
            train_params[config_name] = value
    if args.resume is not None:
        train_params["resume_from_checkpoint"] = args.resume
    if args.checkpoint_dir is None and (args.cache_dir or args.massnet_dir):
        prior = train_params.get("resume_from_checkpoint")
        training_root = Path(args.cache_dir or args.massnet_dir).resolve().parent / "NLSearch_residue_runs"
        new_run = training_root / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        train_params["checkpoint_dir"] = str(Path(prior).resolve().parent if prior else new_run / "checkpoints")

    pl.seed_everything(int(train_params.get("seed", 42)), workers=True)
    datamodule = create_datamodule(
        data_path=args.data,
        train_pairs=args.train_pairs,
        val_pairs=args.val_pairs,
        meta_params=meta_params,
        train_params=train_params,
    )
    model = NLSearchModel(model_params, train_params, meta_params)
    print(f"[model] NLSearch hypotheses={len(model.hypotheses)} "
          f"cleavage_channels={model.encoder.cleavage_encoder[0].in_channels} "
          f"trainable_parameters={sum(p.numel() for p in model.parameters() if p.requires_grad):,}",
          flush=True)

    if args.smoke_test:
        run_smoke_test(datamodule, model)
        return

    resume = train_params.get("resume_from_checkpoint")
    if resume and not Path(resume).exists():
        raise FileNotFoundError(f"Checkpoint not found: {resume}")

    checkpoint_dir = resolve_checkpoint_dir(args.config, train_params.get("checkpoint_dir"))
    if not resume and any(checkpoint_dir.iterdir()):
        raise FileExistsError(f"Checkpoint directory is not empty: {checkpoint_dir}; use a fresh run or --resume.")
    effective = {**config, "Train": {**train_params, "checkpoint_dir": str(checkpoint_dir)}}
    effective_path = checkpoint_dir.parent / "config.yaml"
    if effective_path.exists():
        previous = yaml.safe_load(effective_path.read_text(encoding="utf-8"))
        if (not resume or previous.get("task") != config.get("task") or previous.get("Meta") != meta_params
                or previous.get("Model") != config["Model"]):
            raise FileExistsError(f"Refusing to reuse unrelated run config at {effective_path}.")
    else:
        with effective_path.open("x", encoding="utf-8") as handle:
            yaml.safe_dump(effective, handle, sort_keys=False)
    print(f"[run] config={effective_path} checkpoints={checkpoint_dir}", flush=True)
    trainer = create_trainer(train_params, checkpoint_dir)
    trainer.fit(model=model, datamodule=datamodule, ckpt_path=resume)


if __name__ == "__main__":
    main()
