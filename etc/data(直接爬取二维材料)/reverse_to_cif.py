import torch
from pymatgen.core import Structure, Lattice
import os

def feature_to_cif(feature_file, output_cif_path):
    """
    将点云字典或包含pos的Data对象还原为CIF文件
    """
    data = torch.load(feature_file)
    
    # 判断是点云字典还是Data对象
    if isinstance(data, dict):
        # 点云格式
        atomic_numbers = data['atomic_numbers'].tolist()
        positions = data['positions'].numpy()
        lattice_matrix = data['lattice'].numpy()
    else:
        # torch_geometric Data对象（必须包含pos字段）
        if not hasattr(data, 'pos'):
            raise ValueError("Data对象缺少pos字段，无法逆向。请重新预处理并保存pos。")
        # 从x中提取原子序数（假设x是原子序数整数或one-hot）
        if data.x.dim() == 2 and data.x.size(1) == 1:
            # 原子序数整数
            atomic_numbers = data.x.squeeze(1).tolist()
        elif data.x.dim() == 2 and data.x.size(1) > 1:
            # one-hot编码：取argmax得到原子序数（需确保编码正确）
            atomic_numbers = torch.argmax(data.x, dim=1).tolist()
            # 注意：one-hot索引从0开始，原子序数需+1
            atomic_numbers = [z+1 for z in atomic_numbers]
        else:
            raise ValueError("无法从x中解析原子序数，请检查特征格式。")
        
        positions = data.pos.numpy()
        lattice_matrix = data.lattice.numpy()
    
    # 创建pymatgen晶格对象
    lattice = Lattice(lattice_matrix)
    
    # 创建Structure
    structure = Structure(lattice, atomic_numbers, positions, coords_are_cartesian=True)
    
    # 保存为CIF
    structure.to(fmt="cif", filename=output_cif_path)
    print(f"已保存: {output_cif_path}")

def batch_reverse(feature_dir, output_cif_dir):
    """
    批量处理特征文件夹中的所有.pt文件，还原为CIF
    """
    os.makedirs(output_cif_dir, exist_ok=True)
    feature_files = [f for f in os.listdir(feature_dir) if f.endswith('.pt')]
    
    for ff in tqdm(feature_files, desc="还原中"):
        material_id = ff.replace('.pt', '')
        feature_path = os.path.join(feature_dir, ff)
        cif_path = os.path.join(output_cif_dir, f"{material_id}.cif")
        try:
            feature_to_cif(feature_path, cif_path)
        except Exception as e:
            print(f"处理 {ff} 失败: {e}")