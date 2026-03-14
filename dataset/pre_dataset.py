from pymatgen.io.cif import CifParser
from pymatgen.core import Structure, Lattice  # Lattice 用于创建新 lattice
import numpy as np
from pathlib import Path
import glob

cif_dir = "./c2db_cif_files"          # 放所有 CIF 的目录
output_dir = Path("./npy/new_2d")

def cif_to_npy(cif_dir: str, output_dir: str, vacuum_thickness: float = None):
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    all_atomic = []
    all_frac_coords = []
    all_num_atoms = []
    all_cell = []

    cif_files = sorted(glob.glob(f"{cif_dir}/*.cif"))
    print(f"找到 {len(cif_files)} 个 .cif 文件，开始处理...")

    success_count = 0
    fail_count = 0

    for cif_file in cif_files:
        print(f"处理: {Path(cif_file).name}", end=" → ")
        try:
            parser = CifParser(cif_file, occupancy_tolerance=10.0)
            structures = parser.get_structures(primitive=False)
            if not structures:
                raise ValueError("CIF 文件中没有解析出任何结构")
            struct = structures[0]

            natoms = len(struct)
            if natoms == 0:
                raise ValueError("结构中没有原子")

            print(f"成功，原子数: {natoms}")

            # 添加真空（手动方式，不依赖旧 transformation）
            if vacuum_thickness is not None and vacuum_thickness > 0:
                lattice_mat = struct.lattice.matrix.copy()
                c_vec = lattice_mat[2, :]
                current_c_length = np.linalg.norm(c_vec)
                
                # 计算伸长因子
                extension_factor = (current_c_length + vacuum_thickness) / current_c_length
                lattice_mat[2, :] *= extension_factor
                
                new_lattice = Lattice(lattice_mat)
                
                struct = Structure(
                    lattice=new_lattice,
                    species=struct.species,
                    coords=struct.frac_coords,
                    coords_are_cartesian=False
                )
                
                new_c_length = np.linalg.norm(lattice_mat[2])
                print(f"  已手动添加约 {vacuum_thickness} Å 真空 (c 从 {current_c_length:.2f} → {new_c_length:.2f} Å)")

            frac_coords = struct.frac_coords
            atomic_nums = np.array(struct.atomic_numbers, dtype=np.int32)

            all_atomic.append(atomic_nums)
            all_frac_coords.append(frac_coords)
            all_num_atoms.append(natoms)
            all_cell.append(struct.lattice.matrix)

            success_count += 1

        except Exception as e:
            print(f"失败: {str(e)[:120]}...")
            fail_count += 1

    print("\n" + "="*80)
    print(f"处理完成：成功 {success_count} 个，失败 {fail_count} 个")

    if success_count == 0:
        print("警告：没有成功读取任何结构，无法生成 .npy 文件")
        return

    np.save(output_dir / "atomic_numbers.npy", np.concatenate(all_atomic))
    np.save(output_dir / "pos.npy",            np.concatenate(all_frac_coords))
    np.save(output_dir / "num_atoms.npy",      np.array(all_num_atoms, dtype=np.int32))
    np.save(output_dir / "cell.npy",           np.array(all_cell, dtype=np.float32))

    print(f"已保存到 {output_dir}")
    print(f"总结构数: {success_count}")
    print(f"总原子数: {np.sum(all_num_atoms)}")

if __name__ == "__main__":
    cif_to_npy(cif_dir, output_dir, 20.0)

