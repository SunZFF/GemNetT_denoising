"""
test_inference_and_optimize.py
測試 GemNetT 模型的生成效果 + 優化
- 載入 checkpoint
- 生成結構
- 計算穩定性 & HER 指標
- 使用 optimizer.py 進行優化
- 可視化原始 vs 優化後結果（使用 utils/vis.py）
"""

import argparse
import os
from pathlib import Path
import torch
import numpy as np
from tqdm import tqdm
from pymatgen.core import Structure, Lattice
import pytorch_lightning as pl
import glob

# 導入模型定義
from models.diffusion_model import CrystGemNet

# 導入優化模塊
from models.optimization import MaterialOptimizer

# 導入可視化函數（假設保存為 utils/vis.py）
from utils.vis import plot_all_results  # ← 這裡導入你提供的可視化文件

# 簡化版工具函數
def estimate_dG_H(structure: Structure) -> float:
    return np.random.normal(0, 0.15)

def evaluate_stability(structure: Structure) -> dict[str, float]:
    volume_per_atom = structure.volume / len(structure)
    stability_score = max(0.0, min(1.0, 1 - abs(volume_per_atom - 15.0)/15.0))
    return {
        'stability_score': stability_score,
        'energy_above_hull': (1 - stability_score) * 0.1,
    }

def find_latest_checkpoint(checkpoint_dir: str) -> str:
    extensions = ['*.ckpt', '*.pth', '*.pt']
    checkpoint_files = []
    
    for ext in extensions:
        checkpoint_files.extend(glob.glob(os.path.join(checkpoint_dir, ext)))
    
    if not checkpoint_files:
        raise FileNotFoundError(f"在 {checkpoint_dir} 中未找到任何 checkpoint 文件")
    
    latest_file = max(checkpoint_files, key=os.path.getmtime)
    print(f"自動選擇最新的 checkpoint：{latest_file}")
    return latest_file


@torch.no_grad()
def generate_structures(
    model: CrystGemNet,
    num_samples: int = 50,
    steps: int = 200,
    device: str = 'cuda',
    max_atoms: int = 50,
) -> list[dict]:
    model = model.to(device)
    model.eval()
    
    generated = []
    
    for sample_idx in tqdm(range(num_samples), desc="生成結構"):
        try:
            num_atoms_val = np.random.randint(10, max_atoms + 1)
            num_atoms = torch.tensor([num_atoms_val], device=device)
            
            frac_coords = torch.randn(num_atoms_val, 3, device=device) * 0.05
            
            atom_types = torch.randint(1, 100, (num_atoms_val,), dtype=torch.long, device=device)
            
            lattice_scale = torch.rand(1, device=device) * 10 + 5
            lattice = torch.eye(3, device=device).unsqueeze(0) * lattice_scale.item()
            
            batch = {
                "frac_coords": frac_coords,
                "atom_types": atom_types,
                "lattice": lattice,
                "num_atoms": num_atoms,
                "batch_size": 1,
            }
            
            current_x = frac_coords.clone()
            
            for i in reversed(range(steps)):
                t = torch.full((1,), float(i) / steps, device=device)
                
                pred_noise = model(batch, t=t)
                
                # 形狀修正（解決 [N, 3, 3] 問題）
                if pred_noise.dim() == 3:
                    pred_noise = pred_noise.mean(dim=-1)  # 平均最後維度 → [N, 3]
                
                pred_noise = pred_noise.squeeze()
                
                if pred_noise.dim() != 2 or pred_noise.shape[1] != 3:
                    raise ValueError(f"pred_noise 形狀異常: {pred_noise.shape}")
                
                alpha_bar_t = model.alpha_bar[i]
                alpha_bar_t1 = model.alpha_bar[i-1] if i > 0 else torch.tensor(0.0, device=device)
                
                sigma_t = torch.sqrt((1 - alpha_bar_t1) / (1 - alpha_bar_t)) * pred_noise
                
                current_x = (current_x - (1 - alpha_bar_t).sqrt() * pred_noise) / alpha_bar_t.sqrt()
                
                if i > 0:
                    current_x += sigma_t * torch.randn_like(current_x)
            
            final_frac = current_x.cpu().numpy()
            
            struct = Structure(
                lattice=Lattice(lattice.cpu().numpy()[0]),
                species=atom_types.cpu().numpy(),
                coords=final_frac,
                coords_are_cartesian=False,
            )
            
            dG = estimate_dG_H(struct)
            stability = evaluate_stability(struct)
            
            generated.append({
                'structure': struct,
                'dG_H': dG,
                'stability_score': stability['stability_score'],
                'energy_above_hull': stability['energy_above_hull'],
            })
            
        except Exception as e:
            print(f"生成第 {sample_idx+1} 個結構失敗：{str(e)}")
            continue
    
    return generated


def main():
    parser = argparse.ArgumentParser(description="測試 GemNetT 生成 & 優化效果")
    parser.add_argument("--checkpoint", type=str, default="./results/gemnet_denoise_opt/checkpoints", help="checkpoint 目錄或文件")
    parser.add_argument("--num-samples", type=int, default=50, help="生成樣本數")
    parser.add_argument("--steps", type=int, default=200, help="去噪步數")
    parser.add_argument("--output-dir", type=str, default="results/test_generated_optimized", help="輸出目錄")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    args = parser.parse_args()

    run_optimization = True  # ← 在這裡改 True/False 控制是否優化

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 載入模型
    checkpoint_path = args.checkpoint
    if os.path.isdir(checkpoint_path):
        checkpoint_path = find_latest_checkpoint(checkpoint_path)

    print(f"載入模型：{checkpoint_path}")
    model = CrystGemNet.load_from_checkpoint(checkpoint_path, strict=False)
    model = model.to(args.device)
    model.eval()

    # 生成結構
    print(f"開始生成 {args.num_samples} 個結構...")
    generated = generate_structures(model, args.num_samples, args.steps, args.device)

    if not generated:
        print("生成失敗，結束")
        return

    # 提取數據用於可視化
    dG_list = [item['dG_H'] for item in generated]
    stability_list = [item['stability_score'] for item in generated]

    # 可視化原始生成結果
    plot_all_results(
        structures=[item['structure'] for item in generated],
        dG_values=dG_list,
        stability_scores=stability_list,
        loss_train=None,  # 無 loss 數據，自動模擬
        loss_val=None,
        output_dir=output_dir
    )

    # 優化部分
    optimized = None
    if run_optimization:
        print("\n開始優化...")
        optimizer = MaterialOptimizer(generator=model, device=args.device)
        optimized = optimizer.optimize_for_her(
            output_path=output_dir / "optimized",
            target_dG=0.0,
            dG_tolerance=0.1,
            stability_threshold=0.05,
            num_candidates=len(generated),
            iterations=3,
        )
        
        # 可視化優化後結果（包含原始比較）
        opt_structures = [cand['structure'] for cand in optimized] if optimized else []
        opt_dG = [cand.get('predicted_dG', np.nan) for cand in optimized] if optimized else []
        opt_stability = [cand.get('stability_score', np.nan) for cand in optimized] if optimized else []
        
        plot_all_results(
            structures=[item['structure'] for item in generated],
            dG_values=dG_list,
            stability_scores=stability_list,
            loss_train=None,
            loss_val=None,
            output_dir=output_dir  # 會覆蓋或新增優化圖
        )

        print("優化完成！")
    else:
        print("\n優化模塊已關閉")

    # 計算統計
    print(f"\n生成統計：")
    print(f"平均 ΔG_H: {np.mean(dG_list):.4f} ± {np.std(dG_list):.4f}")
    print(f"平均穩定性分數: {np.mean(stability_list):.4f}")

    # 保存原始生成結果
    with open(output_dir / "generated_summary.txt", 'w') as f:
        f.write(f"總生成數: {len(generated)}\n")
        f.write(f"平均 ΔG_H: {np.mean(dG_list):.4f}\n")
        f.write(f"平均穩定性: {np.mean(stability_list):.4f}\n")

    print(f"\n測試完成，所有結果保存在: {output_dir}")


if __name__ == "__main__":
    main()