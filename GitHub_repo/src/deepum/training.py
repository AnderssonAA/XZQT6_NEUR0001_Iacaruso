"""Two-stage DeepUnitMatch training: AE pretrain, then contrastive fine-tune.

Both stages support resumption: re-run and they pick up from the last
checkpoint in ``model_dir``.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from DeepUnitMatch.utils.AE_npdataset import AE_NeuropixelsDataset
from DeepUnitMatch.utils.npdataset import (
    NeuropixelsDataset,
    TrainExperimentBatchSampler,
    ValidationExperimentBatchSampler,
)
from DeepUnitMatch.utils.mymodel import (
    SpatioTemporalAutoEncoder_V2,
    SpatioTemporalCNN_V2,
)
from DeepUnitMatch.utils.losses import AELoss, CustomClipLoss, Projector


def _latest_checkpoint(ckpt_dir: Path) -> Path | None:
    files = sorted(ckpt_dir.glob("ckpt_epoch_*"), key=lambda p: int(p.name.split("_")[-1]))
    return files[-1] if files else None


def pretrain_autoencoder(
    snippets_dir: Path,
    model_dir: Path,
    *,
    epochs: int = 300,
    batch_size: int = 32,
    lr: float = 1e-5,
    device: torch.device | str = "cpu",
    experiment_name: str = "deepUM",
) -> Path:
    """Stage 1: train the spatio-temporal autoencoder. Returns the final
    checkpoint path."""
    device = torch.device(device)
    ckpt_dir = Path(model_dir) / "AE_experiments" / experiment_name / "ckpt"
    log_dir = Path(model_dir) / "AE_experiments" / experiment_name / "log"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    dataset = AE_NeuropixelsDataset(str(snippets_dir), batch_size=batch_size)
    print(f"AE dataset: {len(dataset)} units")

    train_n = int(0.9 * len(dataset))
    val_n = int(0.05 * len(dataset))
    test_n = len(dataset) - train_n - val_n
    train_ds, val_ds, _ = torch.utils.data.random_split(dataset, [train_n, val_n, test_n])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=True, num_workers=0)

    model = SpatioTemporalAutoEncoder_V2(n_channel=30, n_time=60, n_output=256).to(device).double()
    loss_fn = AELoss(lambda1=0.0, lambda2=1.0).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    start_epoch = 0
    if (last := _latest_checkpoint(ckpt_dir)) is not None:
        ckpt = torch.load(str(last), map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        print(f"Resuming AE training from epoch {start_epoch}")

    writer = SummaryWriter(log_dir=str(log_dir))
    for epoch in range(start_epoch, epochs):
        model.train()
        train_losses = []
        for data in train_loader:
            data = data.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(data), data)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for data in val_loader:
                data = data.to(device)
                val_losses.append(loss_fn(model(data), data).item())

        tl, vl = np.mean(train_losses), np.mean(val_losses)
        writer.add_scalar("Train/Loss", tl, epoch)
        writer.add_scalar("Val/Loss", vl, epoch)
        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"  AE epoch {epoch:3d}/{epochs}  train={tl:.6f}  val={vl:.6f}")

        torch.save({
            "model": model.state_dict(),
            "encoder": model.encoder.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
        }, str(ckpt_dir / f"ckpt_epoch_{epoch}"))

    writer.close()
    print("AE pretraining complete")
    return ckpt_dir / f"ckpt_epoch_{epochs - 1}"


def finetune_contrastive(
    snippets_dir: Path,
    model_dir: Path,
    ae_checkpoint: Path,
    *,
    epochs: int = 200,
    batch_size: int = 32,
    lr_backbone: float = 2e-5,
    lr_spatial: float = 5e-5,
    lr_fc: float = 2e-4,
    lr_projector: float = 5e-4,
    eta_min: float = 1e-6,
    force_restart: bool = False,
    device: torch.device | str = "cpu",
    experiment_name: str = "deepUM",
) -> Path:
    """Stage 2: contrastive fine-tuning of the AE-pretrained encoder.

    Backbone (ConvBlock1/2) uses a small LR to preserve coarse features;
    SpatialBlock and FcBlock use larger LRs to learn neuron-discriminative
    embeddings. The cosine schedule decays each group's LR to ``eta_min``.
    """
    device = torch.device(device)
    ckpt_dir = Path(model_dir) / "experiments" / experiment_name / "ckpt"
    log_dir = Path(model_dir) / "experiments" / experiment_name / "log"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    if force_restart and ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        print("force_restart=True: cleared FT checkpoints, restarting from AE init")

    dataset = NeuropixelsDataset(str(snippets_dir), batch_size=batch_size, mode="train")
    train_loader = DataLoader(dataset, batch_sampler=TrainExperimentBatchSampler(dataset, batch_size, shuffle=True))
    val_loader = DataLoader(dataset, batch_sampler=ValidationExperimentBatchSampler(dataset, shuffle=True))

    encoder = SpatioTemporalCNN_V2(n_channel=30, n_time=60, n_output=256).to(device).double()
    ae_ckpt = torch.load(str(ae_checkpoint), map_location=device)
    encoder.load_state_dict(ae_ckpt["encoder"])
    for p in encoder.parameters():
        p.requires_grad = True

    projector = Projector(input_dim=256, output_dim=128, hidden_dim=128,
                           n_hidden_layers=1, dropout=0.1).to(device).double()
    clip_loss_fn = CustomClipLoss().to(device)

    backbone = [p for n, p in encoder.named_parameters() if n.startswith(("ConvBlock1", "ConvBlock2"))]
    spatial = [p for n, p in encoder.named_parameters() if n.startswith("SpatialBlock")]
    fc = [p for n, p in encoder.named_parameters() if n.startswith("FcBlock")]
    optimizer = optim.Adam([
        {"params": backbone,                                                          "lr": lr_backbone},
        {"params": spatial,                                                           "lr": lr_spatial},
        {"params": fc,                                                                "lr": lr_fc},
        {"params": list(projector.parameters()) + list(clip_loss_fn.parameters()),    "lr": lr_projector},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=eta_min)

    start_epoch = 0
    if (last := _latest_checkpoint(ckpt_dir)) is not None:
        ckpt = torch.load(str(last), map_location=device)
        encoder.load_state_dict(ckpt["model"])
        if "projector" in ckpt:
            projector.load_state_dict(ckpt["projector"])
        optimizer.load_state_dict(ckpt["optimizer"])
        clip_loss_fn.load_state_dict(ckpt["clip_loss"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        else:
            for _ in range(ckpt["epoch"] + 1):
                scheduler.step()
        start_epoch = ckpt["epoch"] + 1
        print(f"Resuming fine-tune from epoch {start_epoch}")
    else:
        print("Starting fine-tune from scratch (using AE checkpoint as init)")

    writer = SummaryWriter(log_dir=str(log_dir))
    for epoch in range(start_epoch, epochs):
        encoder.train()
        clip_loss_fn.train()
        train_losses = []
        for est, cand, _, _, _ in train_loader:
            est, cand = est.to(device), cand.to(device)
            optimizer.zero_grad()
            loss = clip_loss_fn(projector(encoder(est)), projector(encoder(cand)))
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        encoder.eval()
        clip_loss_fn.eval()
        val_losses = []
        with torch.no_grad():
            for est, cand, _, _, _ in val_loader:
                est, cand = est.to(device), cand.to(device)
                val_losses.append(clip_loss_fn(projector(encoder(est)), projector(encoder(cand))).item())

        tl, vl = np.mean(train_losses), np.mean(val_losses)
        scheduler.step()
        cur_lr = scheduler.get_last_lr()[2]  # FcBlock LR
        writer.add_scalar("Train/Loss", tl, epoch)
        writer.add_scalar("Val/Loss", vl, epoch)
        writer.add_scalar("LR/FcBlock", cur_lr, epoch)
        print(f"  FT epoch {epoch:2d}/{epochs}  train={tl:.6f}  val={vl:.6f}  lr={cur_lr:.2e}")

        torch.save({
            "model": encoder.state_dict(),
            "projector": projector.state_dict(),
            "optimizer": optimizer.state_dict(),
            "clip_loss": clip_loss_fn.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
        }, str(ckpt_dir / f"ckpt_epoch_{epoch}"))

    writer.close()
    print("Contrastive fine-tuning complete")
    return ckpt_dir / f"ckpt_epoch_{epochs - 1}"


def train_deepum(
    snippets_dir: Path,
    model_dir: Path,
    *,
    ae_epochs: int = 300,
    ft_epochs: int = 200,
    batch_size: int = 32,
    device: torch.device | str = "cpu",
    experiment_name: str = "deepUM",
    force_restart_ft: bool = False,
) -> Path:
    """Run both training stages and return the final fine-tune checkpoint."""
    ae_ckpt = pretrain_autoencoder(
        snippets_dir, model_dir,
        epochs=ae_epochs, batch_size=batch_size, device=device,
        experiment_name=experiment_name,
    )
    return finetune_contrastive(
        snippets_dir, model_dir, ae_ckpt,
        epochs=ft_epochs, batch_size=batch_size, device=device,
        experiment_name=experiment_name, force_restart=force_restart_ft,
    )
