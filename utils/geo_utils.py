"""
材料稳定性计算和HER性能评估工具函数
"""

import numpy as np
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher

# 初始化结构匹配器（用于去重等，但此处暂未使用）
_structure_matcher = StructureMatcher(
    stol=0.5,
    angle_tol=5,
    ltol=0.3
)

def estimate_dG_H(structure: Structure) -> float:
    """
    估算HER反应的ΔG_H值（简化代理）
    实际应用应替换为训练好的ML模型预测
    
    Args:
        structure: pymatgen Structure对象
    
    Returns:
        预测的ΔG_H值 (eV)
    """
    # TODO: 替换为真实的ΔG_H预测模型
    # 临时使用结构特征生成确定性伪随机值
    # 使用公式的哈希值作为种子
    hash_val = hash(structure.formula) % 2**32
    np.random.seed(hash_val)
    return np.random.normal(0, 0.2)

def evaluate_stability(structure: Structure) -> dict:
    """
    评估结构稳定性
    
    Args:
        structure: pymatgen Structure对象
    
    Returns:
        包含稳定性指标的字典:
        - stability_score: 0-1之间的稳定性评分（越高越稳定）
        - energy_above_hull: 能量高于凸包（简化估算）
        - volume_per_atom: 每原子体积
    """
    # TODO: 替换为真实的DFT计算或ML预测
    # 临时使用几何特征估算
    num_atoms = len(structure)
    volume = structure.volume
    volume_per_atom = volume / num_atoms
    
    # 简化的稳定性评分：体积越接近典型值（15 Å³/atom）越稳定
    typical_vol = 15.0
    vol_error = abs(volume_per_atom - typical_vol) / typical_vol
    stability_score = 1.0 - min(vol_error, 1.0)
    
    # 简化的能量高于凸包（与稳定性评分负相关）
    energy_above_hull = (1 - stability_score) * 0.1
    
    return {
        'stability_score': stability_score,
        'energy_above_hull': energy_above_hull,
        'volume_per_atom': volume_per_atom
    }

def compute_her_metrics(dG_values: list) -> dict:
    """
    计算一批结构的HER性能统计指标
    
    Args:
        dG_values: ΔG_H值列表
    
    Returns:
        统计指标字典
    """
    arr = np.array(dG_values)
    return {
        'mean': float(np.mean(arr)),
        'std': float(np.std(arr)),
        'min': float(np.min(arr)),
        'max': float(np.max(arr)),
        'near_zero_ratio': float(np.mean(np.abs(arr) < 0.1))
    }

def compute_stability_metrics(stability_scores: list) -> dict:
    """
    计算稳定性评分统计
    
    Args:
        stability_scores: 稳定性评分列表
    
    Returns:
        统计指标
    """
    arr = np.array(stability_scores)
    return {
        'mean': float(np.mean(arr)),
        'median': float(np.median(arr)),
        'std': float(np.std(arr)),
        'min': float(np.min(arr)),
        'max': float(np.max(arr))
    }