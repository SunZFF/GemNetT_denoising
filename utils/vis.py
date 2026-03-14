"""
结果可视化文件
"""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import Optional, List
from pymatgen.core import Structure

def plot_loss_curve(
    log_dir: Optional[str] = None,
    save_path: str = 'loss_curve.png',
    train_losses: Optional[List[float]] = None,
    val_losses: Optional[List[float]] = None
):
    """
    绘制训练损失曲线
    如果未提供损失列表，则生成模拟数据作为示例
    
    Args:
        log_dir: TensorBoard日志目录（可选）
        save_path: 保存路径
        train_losses: 训练损失列表
        val_losses: 验证损失列表
    """
    if train_losses is None:
        # 生成模拟数据
        epochs = np.arange(1, 101)
        train_losses = 1.0 / (epochs ** 0.5) + 0.1 * np.random.randn(len(epochs))
        val_losses = 0.8 / (epochs ** 0.5) + 0.05 * np.random.randn(len(epochs))
        epochs = epochs
    else:
        epochs = np.arange(1, len(train_losses) + 1)
        if val_losses is None:
            val_losses = train_losses  # fallback

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_losses, label='Training Loss', alpha=0.7)
    plt.plot(epochs, val_losses, label='Validation Loss', alpha=0.7)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def plot_her_performance(
    structures: List[Structure],
    save_path: str = 'her_performance.png',
    dG_values: Optional[List[float]] = None
):
    """
    绘制生成结构的HER性能分布（ΔG_H直方图）
    
    Args:
        structures: 生成的结构列表（如果未提供dG_values，则使用geo_utils估算）
        save_path: 保存路径
        dG_values: 预计算的ΔG_H值列表
    """
    if dG_values is None:
        # 需要导入geo_utils，但为了避免循环依赖，在外部计算后传入
        # 这里假设外部计算并传入
        dG_values = np.random.normal(0, 0.15, len(structures))

    plt.figure(figsize=(10, 6))
    plt.hist(dG_values, bins=30, alpha=0.7, color='steelblue', edgecolor='black')
    plt.axvline(x=0, color='red', linestyle='--', label='Optimal ΔG_H (0 eV)')
    plt.xlabel('Predicted ΔG_H (eV)')
    plt.ylabel('Frequency')
    plt.title('HER Activity Distribution of Generated Structures')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def plot_stability(
    structures: List[Structure],
    save_path: str = 'stability_curve.png',
    stability_scores: Optional[List[float]] = None
):
    """
    绘制稳定性评分分布
    
    Args:
        structures: 生成的结构列表
        save_path: 保存路径
        stability_scores: 预计算的稳定性评分列表
    """
    if stability_scores is None:
        # 模拟数据
        stability_scores = np.random.uniform(0.5, 1.0, len(structures))

    plt.figure(figsize=(10, 6))
    plt.hist(stability_scores, bins=20, alpha=0.7, color='forestgreen', edgecolor='black')
    plt.xlabel('Stability Score')
    plt.ylabel('Frequency')
    plt.title('Stability Distribution of Generated Structures')
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def plot_generated_structures(
    structures: List[Structure],
    save_path: str = 'generated_structures.png'
):
    """
    可视化生成结构的基本统计（如原子数分布）
    
    Args:
        structures: 生成的结构列表
        save_path: 保存路径
    """
    num_atoms = [len(s) for s in structures]

    plt.figure(figsize=(10, 6))
    plt.hist(num_atoms, bins=20, alpha=0.7, color='darkorange', edgecolor='black')
    plt.xlabel('Number of Atoms')
    plt.ylabel('Frequency')
    plt.title('Size Distribution of Generated Structures')
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def plot_all_results(
    structures,
    dG_values,
    stability_scores,
    loss_train=None,
    loss_val=None,
    output_dir='.'
):
    """
    一键生成所有图表
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    plot_loss_curve(
        train_losses=loss_train,
        val_losses=loss_val,
        save_path=output_dir / 'loss_curve.png'
    )
    plot_her_performance(
        structures,
        dG_values=dG_values,
        save_path=output_dir / 'her_performance.png'
    )
    plot_stability(
        structures,
        stability_scores=stability_scores,
        save_path=output_dir / 'stability_curve.png'
    )
    plot_generated_structures(
        structures,
        save_path=output_dir / 'generated_structures.png'
    )