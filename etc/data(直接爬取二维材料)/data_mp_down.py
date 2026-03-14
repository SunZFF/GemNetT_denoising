"""
Materials Project (MP) 三维无机晶体结构数据集爬取脚本
适用于 mp-api == 0.46.0
修正字段请求错误，优化结构获取方式
"""

import os
import time
import pandas as pd
from tqdm import tqdm
from mp_api.client import MPRester
from pymatgen.io.cif import CifWriter
import warnings
warnings.filterwarnings('ignore')

# ==================== 配置区域 ====================
API_KEY = "rxLSbmEZ3uzWlhEOeYrPMlkFLm9IbFaQ"  # API密钥
OUTPUT_DIR = "mp_3d_crystals"
STRUCTURE_DIR = os.path.join(OUTPUT_DIR, "cifs")
METADATA_FILE = os.path.join(OUTPUT_DIR, "metadata.csv")
BATCH_SIZE = 500
MAX_MATERIALS = 1000  # 设为 None 获取全部
# =================================================

os.makedirs(STRUCTURE_DIR, exist_ok=True)

def fetch_materials_data(api_key, max_materials=None):
    materials_data = []
    
    with MPRester(api_key) as mpr:
        print("正在连接Materials Project API...")
        query_params = {
            "energy_above_hull": (0, 0.1),
            "nsites": (4, 200),
            "num_elements": (1, 6),
            "fields": [
                "material_id", "formula_pretty", "structure", "band_gap",
                "energy_above_hull", "formation_energy_per_atom",
                "nsites", "nelements", "density", "volume", "symmetry"
            ]
        }
        
        print(f"查询参数: {query_params}")
        results = mpr.materials.summary.search(**query_params)
        total_materials = len(results)
        print(f"符合基础条件的材料总数: {total_materials}")
        
        if max_materials and max_materials < total_materials:
            results = results[:max_materials]
            print(f"限制获取数量为: {max_materials}")
        
        for doc in tqdm(results, desc="处理材料数据"):
            try:
                material_id = doc.material_id
                structure = doc.structure
                if structure is None:
                    structure = mpr.get_structure_by_material_id(material_id, final=True)
                if structure is None:
                    print(f"警告: {material_id} 无法获取结构，跳过")
                    continue
                
                # 修正后的对称性提取
                if hasattr(doc, 'symmetry') and doc.symmetry is not None:
                    symmetry = doc.symmetry
                    crystal_system = getattr(symmetry, 'crystal_system', 'unknown')
                    spacegroup_symbol = getattr(symmetry, 'symbol', 'unknown')
                else:
                    crystal_system = 'unknown'
                    spacegroup_symbol = 'unknown'
                
                material_entry = {
                    "material_id": material_id,
                    "formula": doc.formula_pretty,
                    "crystal_system": crystal_system,
                    "spacegroup": spacegroup_symbol,
                    "nsites": doc.nsites,
                    "nelements": doc.nelements,
                    "band_gap": doc.band_gap,
                    "energy_above_hull": doc.energy_above_hull,
                    "formation_energy_per_atom": doc.formation_energy_per_atom,
                    "density": doc.density,
                    "volume": doc.volume,
                    "structure": structure,
                }
                materials_data.append(material_entry)
                
                if len(materials_data) % BATCH_SIZE == 0:
                    time.sleep(1)
                    
            except Exception as e:
                print(f"\n处理 {material_id if 'material_id' in locals() else 'unknown'} 时出错: {e}")
                continue
    
    print(f"成功获取 {len(materials_data)} 个材料数据")
    return materials_data

def save_cif_files_and_metadata(materials_data):
    metadata_records = []
    
    for entry in tqdm(materials_data, desc="保存CIF文件"):
        try:
            material_id = entry["material_id"]
            structure = entry["structure"]
            
            cif_path = os.path.join(STRUCTURE_DIR, f"{material_id}.cif")
            
            # 使用 to() 方法生成 CIF 字符串，手动写入文件
            cif_string = structure.to(fmt="cif")
            with open(cif_path, 'w', encoding='utf-8') as f:
                f.write(cif_string)
            
            # 保存元数据（排除 structure 对象）
            metadata_record = {k: v for k, v in entry.items() if k != "structure"}
            metadata_record["cif_path"] = cif_path
            metadata_records.append(metadata_record)
            
        except Exception as e:
            print(f"\n保存 {material_id} 的CIF文件时出错: {e}")
            # 打印详细错误信息以便调试
            import traceback
            traceback.print_exc()
    
    # 后续保存元数据到 CSV 的代码保持不变
    if metadata_records:
        df = pd.DataFrame(metadata_records)
        df.to_csv(METADATA_FILE, index=False)
        print(f"\n元数据已保存至: {METADATA_FILE}")
        print(f"CIF文件已保存至: {STRUCTURE_DIR}")
        print(f"共保存 {len(metadata_records)} 个材料")
        
        print("\n=== 数据集统计 ===")
        print(f"晶系分布:\n{df['crystal_system'].value_counts()}")
        print(f"\n元素种类分布:\n{df['nelements'].value_counts().sort_index()}")
        print(f"\n带隙统计: 均值={df['band_gap'].mean():.3f} eV, 中位数={df['band_gap'].median():.3f} eV")
    else:
        print("警告: 没有成功保存任何材料")

def main():
    print("=" * 60)
    print("Materials Project 三维晶体数据集下载工具")
    print(f"API版本: mp-api==0.46.0")
    print("=" * 60)
    
    materials_data = fetch_materials_data(API_KEY, max_materials=MAX_MATERIALS)
    
    if not materials_data:
        print("错误: 未能获取任何材料数据，请检查API密钥和网络连接")
        return
    
    save_cif_files_and_metadata(materials_data)
    
    print("\n数据集构建完成！")
    print(f"数据位置: {os.path.abspath(OUTPUT_DIR)}")

if __name__ == "__main__":
    main()