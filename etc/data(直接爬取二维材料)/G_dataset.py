"""
三维晶体CIF文件 → 标准化结构 → 图/点云特征（torch_geometric Data对象）
依赖: pymatgen, numpy, scipy, torch, torch-geometric==2.7.0
安装: pip install pymatgen numpy scipy torch torch-geometric==2.7.0
"""

import os
import torch
import numpy as np
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from scipy.spatial import cKDTree
from torch_geometric.data import Data, DataLoader
from tqdm import tqdm

class CrystalFeatureExtractor:
    """晶体特征提取器（手动建边，无torch-cluster依赖）"""
    
    def __init__(self, radius=8.0, max_neighbors=12, use_one_hot=False):
        """
        Args:
            radius: 建边截断半径（Å）
            max_neighbors: 每个原子的最大邻居数（若为None则不限制）
            use_one_hot: 节点特征是否使用one-hot编码（否则为原子序数整数）
        """
        self.radius = radius
        self.max_neighbors = max_neighbors
        self.use_one_hot = use_one_hot
        self.num_elements = 118  # 原子序数范围1-118
        
    def standardize_structure(self, structure):
        """标准化为初基胞（晶体学标准）"""
        sga = SpacegroupAnalyzer(structure)
        return sga.get_primitive_standard_structure()
    
    def get_atomic_features(self, atomic_numbers):
        """生成原子特征向量"""
        if self.use_one_hot:
            # one-hot编码 [num_atoms, 118]
            features = np.zeros((len(atomic_numbers), self.num_elements))
            for i, z in enumerate(atomic_numbers):
                features[i, z-1] = 1.0
            return torch.tensor(features, dtype=torch.float)
        else:
            # 直接返回原子序数作为索引 [num_atoms, 1]
            return torch.tensor(atomic_numbers, dtype=torch.long).view(-1, 1)
    
    def build_radius_graph(self, positions):
        """
        手动构建半径图（基于cKDTree）
        返回: edge_index [2, E], edge_attr [E, 4]
        """
        # positions: numpy array of shape [N, 3]
        tree = cKDTree(positions)
        # 查询半径内所有邻居对（不包括自身）
        pairs = tree.query_pairs(r=self.radius, output_type='ndarray')  # shape [num_pairs, 2]
        
        # 转换为双向边（无向图）
        edges = np.vstack([pairs, pairs[:, [1,0]]])  # [2, 2*E]
        src, dst = edges[0], edges[1]
        
        # 如果限制最大邻居数，需按距离排序后截取（此处简化，仅示意）
        # 真实应用可在此加入距离排序逻辑，确保每个节点邻居数不超过max_neighbors
        
        # 计算边特征：相对位移 + 距离
        pos_src = positions[src]
        pos_dst = positions[dst]
        rel_pos = pos_src - pos_dst                     # [E, 3]
        dist = np.linalg.norm(rel_pos, axis=1, keepdims=True)  # [E, 1]
        edge_attr = np.concatenate([rel_pos, dist], axis=1)    # [E, 4]
        
        return torch.tensor(src, dtype=torch.long), torch.tensor(dst, dtype=torch.long), torch.tensor(edge_attr, dtype=torch.float)
    
    def structure_to_pointcloud(self, structure, material_id, properties=None):
        """
        转换为点云格式（字典，适用于扩散模型）
        """
        std_struct = self.standardize_structure(structure)
        atomic_numbers = [site.specie.number for site in std_struct]
        positions = std_struct.cart_coords
        lattice = std_struct.lattice.matrix
        
        data = {
            'material_id': material_id,
            'atomic_numbers': torch.tensor(atomic_numbers, dtype=torch.long),
            'positions': torch.tensor(positions, dtype=torch.float),
            'lattice': torch.tensor(lattice, dtype=torch.float),
            'num_atoms': len(atomic_numbers)
        }
        if properties:
            data['properties'] = properties
        return data
    
    def structure_to_torchgeo_data(self, structure, material_id, properties=None):
        """
        转换为 torch_geometric.data.Data 对象（图格式）
        包含: x (节点特征), edge_index, edge_attr, lattice, material_id, num_atoms
        """
        std_struct = self.standardize_structure(structure)
        atomic_numbers = [site.specie.number for site in std_struct]
        positions = std_struct.cart_coords
        
        # 节点特征
        x = self.get_atomic_features(atomic_numbers)  # [N, F]
        
        # 构建边
        src, dst, edge_attr = self.build_radius_graph(positions)  # src,dst [E], edge_attr [E,4]
        edge_index = torch.stack([src, dst], dim=0)  # [2, E]
        
        lattice = torch.tensor(std_struct.lattice.matrix, dtype=torch.float)
        
        # 创建 Data 对象
        data = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            lattice=lattice,
            num_atoms=len(atomic_numbers),
            material_id=material_id
            pos=torch.tensor(positions, dtype=torch.float)  # 保存原子坐标
        )
        
        if properties:
            # 将属性作为额外字段添加到 Data 对象中
            for key, value in properties.items():
                if isinstance(value, (int, float)):
                    setattr(data, key, torch.tensor([value], dtype=torch.float))
                elif isinstance(value, str):
                    setattr(data, key, value)
                else:
                    setattr(data, key, value)
        return data

def process_cif_files(cif_dir, output_dir, feature_type='torchgeo', **extractor_kwargs):
    """
    批量处理CIF文件并保存特征
    Args:
        cif_dir: CIF文件目录
        output_dir: 输出目录
        feature_type: 'pointcloud' 或 'torchgeo'
        extractor_kwargs: 传递给CrystalFeatureExtractor的参数
    """
    os.makedirs(output_dir, exist_ok=True)
    extractor = CrystalFeatureExtractor(**extractor_kwargs)
    
    cif_files = [f for f in os.listdir(cif_dir) if f.endswith('.cif')]
    print(f"找到 {len(cif_files)} 个CIF文件")
    
    # 可选：读取元数据（如果有）
    # import pandas as pd
    # metadata_df = pd.read_csv(os.path.join(os.path.dirname(cif_dir), 'metadata.csv'))
    # metadata_dict = {row['material_id']: row.to_dict() for _, row in metadata_df.iterrows()}
    
    for cif_file in tqdm(cif_files, desc="处理中"):
        material_id = cif_file.replace('.cif', '')
        cif_path = os.path.join(cif_dir, cif_file)
        
        try:
            structure = Structure.from_file(cif_path)
            # properties = metadata_dict.get(material_id, {})  # 若有元数据可传
            
            if feature_type == 'pointcloud':
                data = extractor.structure_to_pointcloud(structure, material_id)  # 字典
                torch.save(data, os.path.join(output_dir, f"{material_id}.pt"))
            else:  # torchgeo
                data = extractor.structure_to_torchgeo_data(structure, material_id)  # Data对象
                torch.save(data, os.path.join(output_dir, f"{material_id}.pt"))
        except Exception as e:
            print(f"处理 {cif_file} 失败: {e}")
    
    print(f"处理完成，结果保存至 {output_dir}")

# ==================== 使用示例 ====================
if __name__ == "__main__":
    # 配置路径（请根据实际情况修改）
    cif_directory = "mp_3d_crystals/cifs"           # 你的CIF文件夹
    output_pointcloud = "mp_3d_crystals/pointcloud" # 点云输出
    output_torchgeo = "mp_3d_crystals/torchgeo"     # torch_geometric Data输出
    
    # 生成点云特征（用于扩散模型）
    process_cif_files(
        cif_dir=cif_directory,
        output_dir=output_pointcloud,
        feature_type='pointcloud',
        radius=8.0,            # 点云不需要建边，但保留参数以统一接口
        max_neighbors=12,
        use_one_hot=False
    )
    
    # 生成 torch_geometric Data 对象（用于GNN）
    process_cif_files(
        cif_dir=cif_directory,
        output_dir=output_torchgeo,
        feature_type='torchgeo',
        radius=8.0,
        max_neighbors=12,
        use_one_hot=False       # 设为True则输出one-hot节点特征
    )
    
    # 验证一个样本
    sample_files = os.listdir(output_torchgeo)
    if sample_files:
        sample = torch.load(os.path.join(output_torchgeo, sample_files[0]))
        print("torch_geometric Data 样本:")
        print(sample)
        print(f"节点特征 x 形状: {sample.x.shape}")
        print(f"边索引 edge_index 形状: {sample.edge_index.shape}")
        print(f"边特征 edge_attr 形状: {sample.edge_attr.shape}")