import numpy as np
from pathlib import Path
import random

# ─── 配置 ────────────────────────────────────────────────
source_dir = Path("./npy/new_2d/")         # 你的原始文件夹
train_dir  = source_dir / "train"
val_dir    = source_dir / "val"

val_ratio = 0.15
seed = 42
# ─────────────────────────────────────────────────────────

random.seed(seed)
np.random.seed(seed)

source_dir.mkdir(exist_ok=True, parents=True)
train_dir.mkdir(exist_ok=True, parents=True)
val_dir.mkdir(exist_ok=True, parents=True)

# 加载源数据
num_atoms_src = np.load(source_dir / "num_atoms.npy")
atomic_src    = np.load(source_dir / "atomic_numbers.npy")
pos_src       = np.load(source_dir / "pos.npy")
cell_src      = np.load(source_dir / "cell.npy")

n_total = len(num_atoms_src)
n_val   = int(n_total * val_ratio)
n_train = n_total - n_val

print(f"总样本数: {n_total}")
print(f"划分 → train: {n_train} 个, val: {n_val} 个")

# 随机打乱索引
indices = np.arange(n_total)
np.random.shuffle(indices)

train_indices = indices[:n_train]
val_indices   = indices[n_train:]

# 计算每个结构的原子范围（start, end）
cumsum = np.cumsum(num_atoms_src)
starts = np.zeros(n_total, dtype=int)
starts[1:] = cumsum[:-1]
ends   = cumsum

# 分割 num_atoms 和 cell（简单索引）
num_atoms_train = num_atoms_src[train_indices]
num_atoms_val   = num_atoms_src[val_indices]
cell_train      = cell_src[train_indices]
cell_val        = cell_src[val_indices]

# 分割展平的 atomic_numbers 和 pos（按范围切片）
atomic_train_list = []
atomic_val_list   = []
pos_train_list    = []
pos_val_list      = []

for idx in train_indices:
    s, e = starts[idx], ends[idx]
    atomic_train_list.append(atomic_src[s:e])
    pos_train_list.append(pos_src[s:e])

for idx in val_indices:
    s, e = starts[idx], ends[idx]
    atomic_val_list.append(atomic_src[s:e])
    pos_val_list.append(pos_src[s:e])

# 合并成展平数组（train/val 各自独立展平）
atomic_train = np.concatenate(atomic_train_list)
atomic_val   = np.concatenate(atomic_val_list)
pos_train    = np.concatenate(pos_train_list)
pos_val      = np.concatenate(pos_val_list)

# 保存
np.save(train_dir / "atomic_numbers.npy", atomic_train)
np.save(val_dir   / "atomic_numbers.npy", atomic_val)
np.save(train_dir / "pos.npy",            pos_train)
np.save(val_dir   / "pos.npy",            pos_val)
np.save(train_dir / "num_atoms.npy",      num_atoms_train)
np.save(val_dir   / "num_atoms.npy",      num_atoms_val)
np.save(train_dir / "cell.npy",           cell_train)
np.save(val_dir   / "cell.npy",           cell_val)

print("\n分割完成！")
print(f"train 原子总数:", len(atomic_train))
print(f"val   原子总数:", len(atomic_val))
print(f"train 目录: {train_dir}")
print(f"val   目录: {val_dir}")
print("\n现在 train 和 val 内部的数据已经匹配，可以直接训练了")