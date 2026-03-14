"""
三维晶体CIF文件 → 标准化结构 → 点云特征（PyG Data对象）
专为MatterGen设计，只输出 atomic_numbers, pos, lattice
"""

import os
import torch
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from torch_geometric.data import Data
from tqdm import tqdm

class CrystalPointCloudExtractor:
    """晶体点云提取器（为MatterGen准备）"""
    
    def __init__(self):
        # 无需任何图参数
        pass
        
    def standardize_structure(self, structure):
        """标准化为初基胞"""
        sga = SpacegroupAnalyzer(structure)
        return sga.get_primitive_standard_structure()
    
    def structure_to_data(self, structure, material_id):
        """
        将pymatgen结构转换为PyG Data对象（点云格式）
        返回 Data(atomic_numbers, pos, lattice, material_id)
        """
        std_struct = self.standardize_structure(structure)
        
        atomic_numbers = [site.specie.number for site in std_struct]
        positions = std_struct.cart_coords
        lattice = std_struct.lattice.matrix
        
        data = Data(
            atomic_numbers=torch.tensor(atomic_numbers, dtype=torch.long),
            pos=torch.tensor(positions, dtype=torch.float),
            lattice=torch.tensor(lattice, dtype=torch.float),
            material_id=material_id
        )
        return data


def process_cif_files(cif_dir, output_dir):
    """
    批量处理CIF文件，保存为点云格式的.pt文件
    """
    os.makedirs(output_dir, exist_ok=True)
    extractor = CrystalPointCloudExtractor()
    
    cif_files = [f for f in os.listdir(cif_dir) if f.endswith('.cif')]
    print(f"找到 {len(cif_files)} 个CIF文件")
    
    for cif_file in tqdm(cif_files, desc="处理中"):
        material_id = cif_file.replace('.cif', '')
        cif_path = os.path.join(cif_dir, cif_file)
        
        try:
            structure = Structure.from_file(cif_path)
            data = extractor.structure_to_data(structure, material_id)
            torch.save(data, os.path.join(output_dir, f"{material_id}.pt"))
        except Exception as e:
            print(f"处理 {cif_file} 失败: {e}")
    
    print(f"处理完成，结果保存至 {output_dir}")


# ==================== 使用示例 ====================
if __name__ == "__main__":
    #cif_directory = "mp_3D_cifs"           # MP的三维材料CIF文件夹
    cif_directory = "c2db_cif_files"      # C2DB的二维材料CIF文件夹
    #output_pointcloud = "pointcloud/3D" # 三维材料点云输出
    output_pointcloud = "pointcloud/2D" # 二维材料点云输出
    
    process_cif_files(cif_directory, output_pointcloud)
    
    # 验证一个样本
    sample_files = os.listdir(output_pointcloud)
    if sample_files:
        sample = torch.load(os.path.join(output_pointcloud, sample_files[0]))
        print("点云样本:")
        print(sample)
        print(f"原子序数: {sample.atomic_numbers}")
        print(f"坐标形状: {sample.pos.shape}")
        print(f"晶格矩阵: {sample.lattice}")