"""
模型定義文件：CrystGemNet (純 GemNetT denoising 模型)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl

from torch.optim import AdamW

from mattergen.common.gemnet.gemnet import GemNetT


class AtomEmbedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=0)
        self.emb_size = embedding_dim

    def forward(self, x):
        return self.embedding(x)


class CrystGemNet(pl.LightningModule):
    def __init__(
        self,
        lr=2e-4,
        weight_decay=1e-6,
        hidden_dim=256,
        num_blocks=4,
        dropout=0.12,
        num_timesteps=1000,
        num_atom_types=100,
        cutoff=5.0,
    ):
        super().__init__()

        self.save_hyperparameters()

        self.num_timesteps = num_timesteps

        beta = torch.linspace(1e-4, 0.02, num_timesteps)
        alpha = 1. - beta
        alpha_bar = torch.cumprod(alpha, dim=0)
        self.register_buffer('alpha_bar', alpha_bar)

        self.timestep_embed = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        atom_embedding = AtomEmbedding(num_atom_types, hidden_dim)

        self.model = GemNetT(
            latent_dim=hidden_dim,
            atom_embedding=atom_embedding,
            num_targets=3,
            num_spherical=7,
            num_radial=6,
            num_blocks=num_blocks,
            emb_size_edge=hidden_dim,
            emb_size_trip=hidden_dim // 2,
            emb_size_rbf=hidden_dim,
            emb_size_cbf=hidden_dim // 2,
            emb_size_bil_trip=hidden_dim,
            num_before_skip=1,
            num_after_skip=2,
            num_concat=1,
            num_atom=3,
            cutoff=cutoff,
            dropout=dropout,
            otf_graph=True,
        )

        self.loss_fn = nn.MSELoss(reduction='mean')
        self.automatic_optimization = True

    def forward(self, batch, t=None):
        frac_coords = batch["frac_coords"]
        atom_types  = batch["atom_types"]
        lattice     = batch["lattice"]
        num_atoms   = batch["num_atoms"]
        batch_size  = batch["batch_size"]

        batch_idx = torch.cat([
            torch.full((n.item(),), i, dtype=torch.long, device=self.device)
            for i, n in enumerate(num_atoms)
        ])

        z = torch.zeros((batch_size, self.hparams.hidden_dim), device=self.device)

        output = self.model(
            z=z,
            frac_coords=frac_coords,
            atom_types=atom_types,
            num_atoms=num_atoms,
            batch=batch_idx,
            lattice=lattice,
        )

        return output.forces

    def training_step(self, batch, batch_idx):
        frac_coords = batch["frac_coords"]
        atom_types  = batch["atom_types"]
        lattice     = batch["lattice"]
        num_atoms   = batch["num_atoms"]
        batch_size  = batch["batch_size"]

        t = torch.randint(0, self.num_timesteps, (batch_size,), device=self.device)
        t_norm = t.float() / self.num_timesteps

        beta = torch.linspace(1e-4, 0.02, self.num_timesteps, device=self.device)
        alpha = 1. - beta
        alpha_bar = torch.cumprod(alpha, dim=0)

        noise = torch.randn_like(frac_coords)

        sqrt_alpha_bar_batch = torch.sqrt(alpha_bar[t.long()])
        sqrt_1m_alpha_bar_batch = torch.sqrt(1.0 - alpha_bar[t.long()])

        sqrt_alpha_bar = sqrt_alpha_bar_batch.repeat_interleave(num_atoms)
        sqrt_1m_alpha_bar = sqrt_1m_alpha_bar_batch.repeat_interleave(num_atoms)

        noisy_coords = (
            sqrt_alpha_bar.unsqueeze(1) * frac_coords +
            sqrt_1m_alpha_bar.unsqueeze(1) * noise
        )

        batch["frac_coords"] = noisy_coords

        pred = self(batch, t=t_norm)

        pred = pred.mean(dim=2)  #可调式

        loss = F.mse_loss(pred, noise, reduction='mean')

        self.log("train_loss", loss, prog_bar=True, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        pred_forces = self(batch)
        target_forces = torch.zeros_like(pred_forces)
        loss = self.loss_fn(pred_forces, target_forces)
        self.log("val_loss", loss, prog_bar=True, sync_dist=True)
        return loss

    def configure_optimizers(self):
        optimizer = AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
            betas=(0.9, 0.95)
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5, verbose=True
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
                "interval": "epoch",
                "frequency": 1,
            }
        }