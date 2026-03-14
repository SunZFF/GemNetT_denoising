"""
MatterGen 路線1 優化版：純 GemNetT 監督訓練（denoising / reconstruction）
目標：穩定跑通、loss 下降、可保存/載入繼續訓練
"""

import os
import warnings
import numpy as np
warnings.filterwarnings("ignore", category=UserWarning)

os.environ["WANDB_DISABLED"] = "true"
os.environ["WANDB_MODE"] = "offline"

import argparse
from pathlib import Path
import torch
import pytorch_lightning as pl
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping

pl.seed_everything(42, workers=True)

# 從模型文件導入訓練用模型
from models.diffusion_model import CrystGemNet


# ─── 資料集部分（不變） ─────────────────────────────────────────────────────
class Npy3DCrystalDataset(torch.utils.data.Dataset):
    def __init__(self, folder_path: str):
        folder = Path(folder_path)
        if not folder.is_dir():
            raise FileNotFoundError(f"資料夾不存在: {folder}")

        self.num_atoms   = np.load(folder / "num_atoms.npy")
        self.cell        = np.load(folder / "cell.npy")
        self.frac_coords = np.load(folder / "pos.npy")
        self.atomic_flat = np.load(folder / "atomic_numbers.npy")

        self.num_samples = len(self.num_atoms)
        self.cumsum_atoms = np.cumsum(self.num_atoms)
        self.start_idx = np.zeros(len(self.num_atoms), dtype=int)
        self.start_idx[1:] = self.cumsum_atoms[:-1]

        print(f"載入資料集：{self.num_samples} 個樣本，總原子數 {self.cumsum_atoms[-1]}")

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        start = self.start_idx[idx]
        natoms = int(self.num_atoms[idx])
        end = start + natoms

        return {
            "frac_coords": torch.as_tensor(self.frac_coords[start:end], dtype=torch.float32),
            "atom_types":  torch.as_tensor(self.atomic_flat[start:end],  dtype=torch.long),
            "lattice":     torch.as_tensor(self.cell[idx], dtype=torch.float32),
            "num_atoms":   natoms,
        }


class Cryst3DDataModule(pl.LightningDataModule):
    def __init__(self, data_root: str, batch_size=24, num_workers=4, pin_memory=True):
        super().__init__()
        self.data_root = Path(data_root)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory

        self.train_dataset = Npy3DCrystalDataset(self.data_root / "train")
        self.val_dataset   = Npy3DCrystalDataset(self.data_root / "val")

    def train_dataloader(self):
        return torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=self.collate_fn
        )

    def val_dataloader(self):
        return torch.utils.data.DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=self.collate_fn
        )

    @staticmethod
    def collate_fn(batch):
        frac_coords_list = [item["frac_coords"] for item in batch]
        atom_types_list  = [item["atom_types"] for item in batch]
        lattice_list     = [item["lattice"] for item in batch]
        num_atoms        = torch.tensor([item["num_atoms"] for item in batch], dtype=torch.long)

        frac_coords = torch.cat(frac_coords_list, dim=0)
        atom_types  = torch.cat(atom_types_list, dim=0)
        lattice     = torch.stack(lattice_list, dim=0)

        return {
            "frac_coords": frac_coords,
            "atom_types":  atom_types,
            "lattice":     lattice,
            "num_atoms":   num_atoms,
            "batch_size":  len(batch),
        }


def main():
    parser = argparse.ArgumentParser(description="MatterGen 路線1 優化版：純 GemNetT 訓練")
    parser.add_argument("--data-root",   type=str, default="./dataset/npy/new_2d/")
    parser.add_argument("--save-dir",    type=str, default="results/gemnet_denoise_opt/")
    parser.add_argument("--batch-size",  type=int, default=4)
    parser.add_argument("--epochs",      type=int, default=300)
    parser.add_argument("--lr",          type=float, default=2e-4)
    parser.add_argument("--gpus",        type=int, default=1)
    parser.add_argument("--precision",   type=str, default="16-mixed")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--resume-from", type=str, default="./results/gemnet_denoise_opt/checkpoints", help="從 checkpoint 繼續訓練")#"./results/gemnet_denoise_opt/checkpoints"
    parser.add_argument("--hidden-dim",  type=int, default=256)
    parser.add_argument("--num-blocks",  type=int, default=4)
    parser.add_argument("--dropout",     type=float, default=0.12)

    args = parser.parse_args()

    save_dir = Path(args.save_dir).resolve()
    save_dir.mkdir(exist_ok=True, parents=True)

    dm = Cryst3DDataModule(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    if args.resume_from:
        resume_path = Path(args.resume_from)
        ckpt_files = list(resume_path.glob("*.ckpt"))
        if ckpt_files:
            latest_ckpt = max(ckpt_files, key=lambda f: f.stat().st_mtime)
            print(f"從最新的 checkpoint 載入：{latest_ckpt}")
            model = CrystGemNet.load_from_checkpoint(str(latest_ckpt))
        else:
            print("未找到 checkpoint，從頭訓練")
            model = CrystGemNet(
                lr=args.lr,
                weight_decay=1e-6,
                hidden_dim=args.hidden_dim,
                num_blocks=args.num_blocks,
                dropout=args.dropout,
            )
    else:
        print("從頭開始訓練 GemNetT")
        model = CrystGemNet(
            lr=args.lr,
            weight_decay=1e-6,
            hidden_dim=args.hidden_dim,
            num_blocks=args.num_blocks,
            dropout=args.dropout,
        )

    checkpoint_callback = ModelCheckpoint(
        dirpath=save_dir / "checkpoints",
        filename="gemnet-ep{epoch:03d}-val{val_loss:.5f}",
        save_top_k=3,
        monitor="val_loss",
        mode="min",
        save_last=True,
        verbose=True,
    )

    early_stop = EarlyStopping(monitor="val_loss", patience=10, mode="min", verbose=True)

    trainer = Trainer(
        accelerator="gpu" if args.gpus > 0 else "cpu",
        devices=args.gpus,
        max_epochs=args.epochs,
        precision=args.precision,
        default_root_dir=save_dir,
        callbacks=[checkpoint_callback, early_stop],
        gradient_clip_val=1.0,
        log_every_n_steps=10,
        check_val_every_n_epoch=1,
        enable_progress_bar=True,
        enable_model_summary=True,
        logger=False,
    )

    print("\n" + "═" * 70)
    print("路線1 優化版訓練開始（純 GemNetT denoising）")
    print(f"資料根目錄：{args.data_root}")
    print(f"保存路徑：{save_dir}")
    print(f"批次大小 / 最大輪數 / 學習率：{args.batch_size} / {args.epochs} / {args.lr:.2e}")
    print("═" * 70 + "\n")

    trainer.fit(model, datamodule=dm)

    print("訓練完成！模型已保存至 checkpoints")
    print("接下來請使用 structure_generator 進行結構生成與優化")


if __name__ == "__main__":
    main()