import os
import time
import warnings
import requests
from pathlib import Path
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from urllib3.exceptions import InsecureRequestWarning

# 关闭SSL警告（不影响功能）
warnings.filterwarnings('ignore', category=InsecureRequestWarning)

# ===================== 核心配置（按需修改） =====================
ID_FILE = "valid_material_ids.txt"       # 有效ID列表文件
CIF_SAVE_FOLDER = "./c2db_cif_files"     # CIF保存目录
FAILED_LOG = "download_failed.log"       # 失败日志（记录失败原因）
REQUEST_DELAY = 3                        # 每次请求间隔（秒）
RETRY_INTERVAL = 60                      # 一轮失败后，重试间隔（秒）
TIMEOUT = 60                             # 请求超时时间（秒）
MAX_RETRY_PER_ROUND = 5                  # 单个ID每轮最大重试次数
# =================================================================

def create_robust_session():
    """创建高容错的请求会话（解决SSL/连接中断）"""
    session = requests.Session()
    # 配置重试策略
    retry_strategy = Retry(
        total=MAX_RETRY_PER_ROUND,
        backoff_factor=2,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        raise_on_status=False
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    
    # 关键配置
    session.verify = False  # 关闭SSL验证
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"
    })
    return session

def load_valid_ids(id_file):
    """加载有效ID列表"""
    if not os.path.exists(id_file):
        print(f"❌ 未找到ID文件：{id_file}")
        return []
    with open(id_file, "r", encoding="utf-8") as f:
        ids = [line.strip() for line in f if line.strip()]
    print(f"✅ 加载到 {len(ids)} 个有效ID")
    return ids

def get_downloaded_ids(cif_folder):
    """获取已下载的ID（从CIF文件名提取）"""
    Path(cif_folder).mkdir(parents=True, exist_ok=True)
    downloaded_ids = []
    for file in os.listdir(cif_folder):
        if file.endswith(".cif"):
            mid = file[:-4]  # 去掉.cif后缀
            downloaded_ids.append(mid)
    return downloaded_ids

def log_failed_id(mid, reason):
    """记录失败ID和原因"""
    with open(FAILED_LOG, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} | {mid} | {reason}\n")

def download_single_cif(mid, save_folder, session):
    """下载单个CIF文件（适配 /{id}/download/cif 链接）"""
    save_path = os.path.join(save_folder, f"{mid}.cif")
    # 已下载则直接返回成功
    if os.path.exists(save_path):
        print(f"ℹ️ {mid}.cif 已下载，跳过")
        return True
    
    # ========== 核心更新：适配真实下载链接 ==========
    # 主链接：https://c2db.fysik.dtu.dk/material/{id}/download/cif
    main_url = f"https://c2db.fysik.dtu.dk/material/{mid}/download/cif"
    # 备用链接（兼容旧格式，防止个别ID链接不同）
    backup_urls = [
        f"https://c2db.fysik.dtu.dk/material/{mid}/cif/",
        f"https://c2db.fysik.dtu.dk/material/{mid}/cif"
    ]
    all_urls = [main_url] + backup_urls
    # ==============================================
    
    for idx, url in enumerate(all_urls):
        try:
            response = session.get(url, timeout=TIMEOUT, allow_redirects=True)
            # 检查响应：状态码200且内容非空（CIF文件有实际内容）
            if response.status_code == 200 and len(response.text) > 0:
                with open(save_path, "w", encoding="utf-8") as f:
                    f.write(response.text)
                print(f"✅ 成功下载：{mid}.cif（链接{idx+1}）")
                return True
            else:
                reason = f"链接{idx+1}失败，状态码：{response.status_code}"
                print(f"ℹ️ {mid} {reason}")
        except Exception as e:
            reason = f"链接{idx+1}出错：{str(e)[:50]}..."
            print(f"ℹ️ {mid} {reason}")
    
    # 所有链接失败，记录日志
    final_reason = "所有链接均失败"
    log_failed_id(mid, final_reason)
    print(f"❌ 下载失败：{mid} | {final_reason}")
    return False

def continuous_download():
    """持续下载：跳过已下载，重试失败，直到全部完成"""
    # 1. 加载基础数据
    valid_ids = load_valid_ids(ID_FILE)
    if not valid_ids:
        return
    session = create_robust_session()
    
    round_count = 1  # 重试轮数
    while True:
        print(f"\n" + "="*60)
        print(f"🔄 第 {round_count} 轮下载开始（{time.strftime('%Y-%m-%d %H:%M:%S')}）")
        print("="*60)
        
        # 2. 获取已下载ID，计算待下载ID
        downloaded_ids = get_downloaded_ids(CIF_SAVE_FOLDER)
        to_download_ids = [mid for mid in valid_ids if mid not in downloaded_ids]
        
        # 3. 无待下载ID则结束
        if len(to_download_ids) == 0:
            print(f"\n🎉 所有ID均已成功下载！共 {len(valid_ids)} 个")
            break
        
        # 4. 本轮下载待下载ID
        print(f"\n📋 本轮待下载：{len(to_download_ids)} 个 | 已下载：{len(downloaded_ids)} 个")
        failed_count = 0
        for mid in to_download_ids:
            if not download_single_cif(mid, CIF_SAVE_FOLDER, session):
                failed_count += 1
            time.sleep(REQUEST_DELAY)  # 间隔避免限流
        
        # 5. 本轮结束，打印统计
        print(f"\n📊 第 {round_count} 轮结束：")
        print(f"   本轮尝试：{len(to_download_ids)} 个")
        print(f"   本轮成功：{len(to_download_ids) - failed_count} 个")
        print(f"   本轮失败：{failed_count} 个")
        
        # 6. 准备下一轮
        round_count += 1
        if failed_count > 0:
            print(f"\n⏳ 等待 {RETRY_INTERVAL} 秒后开始下一轮重试...")
            time.sleep(RETRY_INTERVAL)
        else:
            break  # 无失败则结束
    
    session.close()
    print(f"\n📝 失败日志已保存到：{FAILED_LOG}")

if __name__ == "__main__":
    print("🚀 启动持续CIF下载程序（适配 /download/cif 链接）")
    print("⚠️  程序会持续运行直到所有ID下载完成，可按 Ctrl+C 手动终止")
    try:
        continuous_download()
    except KeyboardInterrupt:
        print(f"\n\n🛑 程序被手动终止")
        print(f"📌 当前已下载 {len(get_downloaded_ids(CIF_SAVE_FOLDER))} 个CIF文件")