import os
import time
import logging
import shutil
from mp_api.client import MPRester
from pymatgen.core import Structure
from pymatgen.analysis.dimensionality import get_dimensionality_cheon

# ==================== 配置参数（请按需修改） ====================
# API 密钥：建议设置为环境变量，避免硬编码
API_KEY = os.getenv("MP_API_KEY","rxLSbmEZ3uzWlhEOeYrPMlkFLm9IbFaQ")  # 请替换或设置环境变量

# 目录设置
RAW_CIF_DIR = "./mp_raw_cifs"          # 原始 CIF 保存目录
FILTERED_CIF_DIR = "./mp_2d_cifs"      # 筛选出的二维材料 CIF 保存目录

# 下载控制
BATCH_SIZE = 100                        # 每批请求的数量
MAX_MATERIALS = 5000                     # 最大下载数量（None 表示不限，谨慎使用）
DELAY_PER_BATCH = 2                      # 每批请求后的延迟（秒）
# ==============================================================

# 配置日志
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def download_materials():
    os.makedirs(RAW_CIF_DIR, exist_ok=True)
    total = 0
    with MPRester(API_KEY) as mpr:
        try:
            logger.info("开始下载数据...")
            docs = mpr.materials.summary.search(
                fields=["material_id", "structure"],
                chunk_size=1000,
                num_chunks=1  # 根据实际情况调整
            )
            for doc in docs:
                if doc.structure:
                    cif_path = os.path.join(RAW_CIF_DIR, f"{doc.material_id}.cif")
                    try:
                        doc.structure.to(filename=cif_path)
                    except Exception as e:
                        logger.warning(f"使用 pymatgen 保存失败，尝试手动写入: {e}")
                        with open(cif_path, 'w', encoding='utf-8') as f:
                            f.write(doc.structure.to(fmt="cif"))
                    total += 1
                    if total % 10 == 0:
                        logger.info(f"已下载 {total} 个文件...")
                        time.sleep(2)
                else:
                    logger.warning(f"材料 {doc.material_id} 无结构")
        except Exception as e:
            logger.error(f"下载出错: {e}")
    logger.info(f"下载完成，共 {total} 个文件")

def is_2d_material(cif_path):
    """
    判断一个 CIF 文件对应的材料是否为二维材料。
    使用 pymatgen 的 get_dimensionality_cheon 方法（基于拓扑分析）。
    """
    try:
        structure = Structure.from_file(cif_path)
        dim = get_dimensionality_cheon(structure)
        return dim == 2
    except Exception as e:
        logger.warning(f"分析 {os.path.basename(cif_path)} 维度时出错: {e}")
        return False

def filter_2d_materials():
    """从已下载的 CIF 文件中筛选出二维材料，并复制到新目录"""
    os.makedirs(FILTERED_CIF_DIR, exist_ok=True)
    count = 0
    total = 0

    for filename in os.listdir(RAW_CIF_DIR):
        if not filename.endswith(".cif"):
            continue
        filepath = os.path.join(RAW_CIF_DIR, filename)
        total += 1
        if is_2d_material(filepath):
            shutil.copy2(filepath, os.path.join(FILTERED_CIF_DIR, filename))
            count += 1
            logger.info(f"✅ 发现二维材料: {filename}")
        else:
            logger.info(f"⏺️ 非二维材料: {filename}")

    logger.info(f"筛选完成，共处理 {total} 个文件，找到 {count} 个二维材料。")
    logger.info(f"二维材料 CIF 已保存至 {FILTERED_CIF_DIR}")

def main():
    logger.info("=== 开始 Materials Project 数据下载与二维筛选 ===")
    download_materials()
    filter_2d_materials()
    logger.info("=== 全部流程结束 ===")

if __name__ == "__main__":
    # 3. 调用 help 函数
    #help(MPRester().materials.summary.search)  
    main()