import os
import re
from bs4 import BeautifulSoup

# ===================== 配置项（根据你的路径修改） =====================
HTML_FOLDER = "./c2db_html_files"  # 存放page_x.html的文件夹
OUTPUT_FILE = "valid_material_ids.txt"  # 保存有效ID的文件路径
# =====================================================================

def extract_material_ids_from_html(html_file_path):
    """从单个HTML文件中精准提取material_id"""
    try:
        # 兼容UTF-8/GBK/GB2312编码读取HTML
        encodings = ["utf-8", "gbk", "gb2312"]
        html_content = None
        for encoding in encodings:
            try:
                with open(html_file_path, "r", encoding=encoding) as f:
                    html_content = f.read()
                break
            except UnicodeDecodeError:
                continue
        if not html_content:
            print(f"⚠️ {html_file_path} 无法解码，跳过")
            return []
        
        # 精准匹配 /material/XXX-1 格式的ID（核心正则）
        pattern = r"/material/([A-Za-z0-9-]+)"
        raw_matches = re.findall(pattern, html_content)
        
        # 过滤纯ID（去掉多余HTML标签，只保留字母/数字/-）
        material_ids = []
        for match in raw_matches:
            pure_id = re.search(r"^[A-Za-z0-9-]+", match)
            if pure_id and "-" in pure_id.group():  # 确保是有效ID格式
                material_ids.append(pure_id.group())
        
        return material_ids
    
    except Exception as e:
        print(f"❌ 解析 {html_file_path} 出错：{str(e)}")
        return []

def main():
    """主流程：提取所有HTML的ID→去重→保存"""
    # 1. 收集所有page_x.html文件
    html_files = []
    for file in os.listdir(HTML_FOLDER):
        if file.endswith(".html") and file.startswith("page_"):
            html_files.append(os.path.join(HTML_FOLDER, file))
    
    if not html_files:
        print(f"❌ 在 {HTML_FOLDER} 中未找到page_*.html文件，请检查路径！")
        return
    
    # 按页码排序（page_1→page_2→...）
    html_files.sort(key=lambda x: int(re.search(r"page_(\d+)\.html", x).group(1)))
    
    # 2. 批量提取ID
    all_ids = []
    for html_file in html_files:
        ids = extract_material_ids_from_html(html_file)
        all_ids.extend(ids)
        print(f"✅ {html_file} 提取到 {len(ids)} 个ID")
    
    # 3. 去重（关键）
    unique_ids = list(set(all_ids))
    # 排序（可选，方便查看）
    unique_ids.sort()
    
    # 4. 保存到文件
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(unique_ids))
    
    # 打印统计信息
    print("\n" + "="*50)
    print(f"📊 提取完成统计：")
    print(f"   原始ID总数：{len(all_ids)}")
    print(f"   去重后有效ID数：{len(unique_ids)}")
    print(f"   已保存到：{os.path.abspath(OUTPUT_FILE)}")
    print(f"   前5个ID示例：{unique_ids[:5]}")
    print("="*50)

if __name__ == "__main__":
    main()