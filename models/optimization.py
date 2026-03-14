"""
優化模塊：HER活性優化、穩定性優化、可合成性預測
作為獨立文件，被訓練腳本或其他推理腳本引用
"""

import torch
import numpy as np
import logging
from typing import Dict, Any, List, Tuple, Optional
from pathlib import Path
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher

logger = logging.getLogger(__name__)


class MaterialOptimizer:
    """
    材料優化器
    實現 HER 活性優化、穩定性優化、可合成性預測
    可獨立運行，或被訓練腳本引用
    """
    
    def __init__(
        self,
        generator,  # 可以是 CrystGemNet 或未來 MatterGenModel
        device: Optional[torch.device] = None,
        use_proxy: bool = True,  # 是否使用簡化代理（無真實預測模型時）
    ):
        self.generator = generator
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.use_proxy = use_proxy
        
        # 結構匹配器，用於去重和新穎性評估
        self.structure_matcher = StructureMatcher(
            stol=0.5, angle_tol=5, ltol=0.3
        )
        
        logger.info(f"優化器初始化完成，使用設備：{self.device}，代理模式：{use_proxy}")

    def optimize_for_her(
        self,
        output_path: Path,
        target_dG: float = 0.0,
        dG_tolerance: float = 0.1,
        stability_threshold: float = 0.05,
        num_candidates: int = 100,
        iterations: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        HER 催化活性優化
        
        從噪聲生成結構 → 預測 ΔG_H → 篩選接近 0 eV 且穩定的結構
        """
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        
        all_candidates = []
        
        for iteration in range(iterations):
            logger.info(f"HER 優化迭代 {iteration+1}/{iterations}")
            
            # 生成候選結構（這裡呼叫 generator 的生成方法）
            structures = self._generate_structures(num_candidates)
            
            for struct in structures:
                # 預測 ΔG_H（代理或真模型）
                predicted_dG = self._predict_dG_H(struct)
                
                # 評估穩定性
                stability_eval = self._evaluate_stability(struct)
                
                candidate = {
                    'structure': struct,
                    'predicted_dG': predicted_dG,
                    'stability_score': stability_eval['stability_score'],
                    'energy_above_hull': stability_eval['energy_above_hull'],
                    'iteration': iteration,
                }
                
                # 篩選符合條件的
                if (abs(predicted_dG - target_dG) < dG_tolerance and
                    stability_eval['energy_above_hull'] < stability_threshold):
                    candidate['selected'] = True
                    all_candidates.append(candidate)
            
            logger.info(f"本輪篩選出 {len(all_candidates)} 個候選")
        
        # 去重 + 排序
        unique_candidates = self._deduplicate(all_candidates)
        unique_candidates.sort(key=lambda x: abs(x['predicted_dG'] - target_dG))
        
        logger.info(f"HER 優化完成，共 {len(unique_candidates)} 個獨特候選")
        return unique_candidates

    def _generate_structures(self, num: int) -> List[Structure]:
        """呼叫 generator 生成結構（需根據你的模型實現）"""
        # 如果 CrystGemNet 有 sampling 方法
        # return self.generator.sample(num_samples=num)
        
        # 佔位：實際需實現從噪聲生成結構的邏輯
        logger.warning("生成邏輯為佔位，請實現 DDIM/DDPM sampling")
        return []  # ← 這裡需要你補上真實生成

    def _predict_dG_H(self, structure: Structure) -> float:
        """預測 ΔG_H（HER 活性）"""
        if self.use_proxy:
            # 簡化代理（可替換成真模型）
            num_atoms = len(structure)
            return np.random.normal(0, 0.15)  # 模擬預測
        else:
            # TODO: 接入真實 ΔG_H 預測模型（如 GNN）
            raise NotImplementedError("真實 ΔG_H 預測尚未實現")

    def _evaluate_stability(self, structure: Structure) -> Dict[str, float]:
        """評估穩定性"""
        # 簡化代理
        volume_per_atom = structure.volume / len(structure)
        stability_score = max(0.0, min(1.0, 1 - abs(volume_per_atom - 15.0)/15.0))
        
        return {
            'stability_score': stability_score,
            'energy_above_hull': (1 - stability_score) * 0.1,
        }

    def _deduplicate(self, candidates: List[Dict]) -> List[Dict]:
        """結構去重"""
        unique = []
        for cand in candidates:
            is_dup = any(self.structure_matcher.fit(cand['structure'], u['structure']) 
                         for u in unique)
            if not is_dup:
                unique.append(cand)
        return unique