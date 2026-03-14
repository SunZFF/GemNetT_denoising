"""
訓練完後的推理 + 優化腳本
從噪聲生成結構 → 使用 optimizer.py 進行 HER/穩定性/可合成性優化
"""

import os
import argparse
from pathlib import Path
import torch
import numpy as np
from typing import List, Dict, Any

# 導入模型定義（CrystGemNet）
from diffusion_model import CrystGemNet

# 導入優化模塊（假設存在）
from optimization import MaterialOptimizer

# 從 pymatgen 導入結構工具（生成 CIF）
from pymatgen.core import Structure, Lattice

# 一個非常簡陋的原子序號 → 符號映射（實際應使用完整的元素週期表）
# 建議改用 pymatgen 的 Element 或你訓練時用的真實映射表
SIMPLE_ATOMIC_NUMBER_TO_SYMBOL = {
    1: "H", 2: "He", 3: "Li", 4: "Be", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 10: "Ne",
    # ... 可自行補全到訓練時實際使用的範圍，例如到 84 或 100
    # 這裡只列出前幾個作為示範，缺少的會 fallback 到 "X"
}


def get_symbol_from_number(z: int) -> str:
    return SIMPLE_ATOMIC_NUMBER_TO_SYMBOL.get(z, "X")


def main():
    parser = argparse.ArgumentParser(description="MatterGen 生成與優化腳本")
    parser.add_argument("--checkpoint-path", type=str, default="../results/gemnet_denoise_opt/checkpoints",
                        help="訓練好的 checkpoint 路徑")
    parser.add_argument("--output-dir", type=str, default="../results/generated_optimized/",
                        help="輸出目錄")
    parser.add_argument("--num-structures", type=int, default=10, help="生成結構數量（debug 先設小）")
    parser.add_argument("--sampling-steps", type=int, default=100, help="DDIM 採樣步數")
    parser.add_argument("--target-dG", type=float, default=0.0, help="HER 目標 ΔG_H 值")
    parser.add_argument("--dG-tolerance", type=float, default=0.1, help="ΔG_H 容忍度")
    parser.add_argument("--stability-threshold", type=float, default=0.05, help="穩定性閾值")
    parser.add_argument("--iterations", type=int, default=3, help="優化迭代輪數")

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    print(f"載入模型從 {args.checkpoint_path}")
    save_dir = Path(args.checkpoint_path)
    checkpoint_files = list(save_dir.glob("*.ckpt"))
    if not checkpoint_files:
        raise FileNotFoundError(f"No checkpoint found in {save_dir}")

    latest_checkpoint = max(checkpoint_files, key=lambda f: f.stat().st_mtime)
    print(f"正在加载最新的 checkpoint 文件：{latest_checkpoint}")

    model = CrystGemNet.load_from_checkpoint(str(latest_checkpoint))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()

    print(f"生成 {args.num_structures} 個結構...")
    generated_structures = generate_structures(model, args.num_structures, args.sampling_steps, device)

    # 保存生成的原始結構
    save_structures(generated_structures, output_dir / "generated_structures.cif")

    print("初始化優化器...")
    optimizer = MaterialOptimizer(generator=model)

    print("開始 HER 優化...")
    optimized_candidates = optimizer.optimize_for_her(
        output_path=output_dir / "optimized",
        target_dG=args.target_dG,
        dG_tolerance=args.dG_tolerance,
        stability_threshold=args.stability_threshold,
        num_candidates=args.num_structures,
        iterations=args.iterations,
    )

    # 保存優化後結構
    save_candidates(optimized_candidates, output_dir / "optimized_candidates.cif")

    print(f"優化完成！結果保存於 {output_dir}")


@torch.no_grad()
def generate_structures(model: CrystGemNet, num_structures: int, sampling_steps: int, device: torch.device) -> List[Structure]:
    structures = []
    num_atom_types = model.hparams.num_atom_types

    for i in range(num_structures):
        print(f"  生成第 {i+1}/{num_structures} 個結構...")

        # 隨機決定原子數（可改成更合理的分布）
        num_atoms = torch.randint(low=8, high=41, size=(1,), device=device)
        total_atoms = num_atoms.item()

        # 初始純噪聲
        frac_coords = torch.randn(total_atoms, 3, device=device)

        # 原子種類（從 1 開始，通常 0 是 padding）
        atom_types = torch.randint(1, num_atom_types, (total_atoms,), device=device)

        # 隨機 lattice （極簡版，實際應從訓練數據分布抽樣或用 spacegroup + 體積）
        # 這裡只是示意，生成的結構幾乎不可能合理
        lattice = torch.diag(torch.rand(3, device=device) * 10 + 3)   # 對角線隨機 3~13 Å

        batch = {
            "frac_coords": frac_coords,
            "atom_types": atom_types,
            "lattice": lattice.unsqueeze(0),          # [1,3,3]
            "num_atoms": num_atoms,
            "batch_size": 1,
        }

        # DDIM 採樣（假設模型輸出的是 noise ε）
        current_x = frac_coords.clone()

        for step in reversed(range(sampling_steps)):
            t = torch.full((1,), step, dtype=torch.long, device=device)
            t_norm = t.float() / model.num_timesteps

            # 前向得到預測 noise
            pred_noise = model(batch, t_norm)               # 假設輸出形狀 [N_atoms, 3]

            #修正形狀
            if pred_noise.dim() == 3 and pred_noise.shape[1] == 3 and pred_noise.shape[2] == 3:
                pred_noise = pred_noise.mean(dim=2)   # 保持與訓練一致
                #print(f"修正後 pred_noise.shape = {pred_noise.shape}")  # 應該看到 [29, 3]

            alpha_bar_t = model.alpha_bar[step]

            if step > 0:
                alpha_bar_prev = model.alpha_bar[step - 1]
            else:
                alpha_bar_prev = torch.tensor(1.0, device=device)

            # 計算預測的 x_0
            sigma_t = 0.0  # 這裡用 deterministic DDIM (eta=0)
            # 如果想加隨機性，可設 eta ∈ [0,1]，然後 sigma_t = eta * ...

            x0_pred = (current_x - (1 - alpha_bar_t).sqrt() * pred_noise) / alpha_bar_t.sqrt()

            direction = (1 - alpha_bar_prev - sigma_t**2).sqrt() * pred_noise

            current_x = alpha_bar_prev.sqrt() * x0_pred + direction

            if step > 0 and sigma_t > 0:
                current_x += sigma_t * torch.randn_like(current_x)

        # 完成去噪後，構建結構
        final_frac = current_x.cpu().numpy()
        final_atom_nums = atom_types.cpu().numpy()
        final_lattice_mat = lattice.cpu().numpy()

        species = [get_symbol_from_number(int(z)) for z in final_atom_nums]

        try:
            struct = Structure(
                lattice=Lattice(final_lattice_mat),
                species=species,
                coords=final_frac,
                coords_are_cartesian=False,
            )
            structures.append(struct)
        except Exception as e:
            print(f"  結構 {i+1} 建構失敗：{e}")
            continue

    return structures


def save_structures(structures: List[Structure], output_file: Path):
    """保存結構到 CIF"""
    with open(output_file, 'w', encoding='utf-8') as f:
        for i, struct in enumerate(structures):
            f.write(f"# Structure {i+1} / {len(structures)}\n")
            f.write(struct.to(fmt="cif"))
            f.write("\n\n")


def save_candidates(candidates: List[Dict], output_file: Path):
    """保存優化候選到 CIF"""
    structures = [cand['structure'] for cand in candidates if 'structure' in cand]
    save_structures(structures, output_file)


if __name__ == "__main__":
    main()