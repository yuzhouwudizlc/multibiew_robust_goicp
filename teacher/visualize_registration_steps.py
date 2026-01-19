import os
import re
import copy
import shutil
import tempfile
import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt
from matplotlib import font_manager
import os

FLOAT_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def parse_transforms(transform_path, expected=7):
    """读取 transforms.txt，返回全局质心、尺度及变换矩阵（归一化坐标系下）。"""
    matrices = []
    current = []
    centroid = None
    scale = None

    with open(transform_path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if line.startswith("Global Centroid"):
                vals = [float(x) for x in FLOAT_RE.findall(line)]
                if len(vals) == 3:
                    centroid = np.array(vals, dtype=float)
            elif line.startswith("Global Scale"):
                vals = [float(x) for x in FLOAT_RE.findall(line)]
                if vals:
                    scale = float(vals[0])
            elif line.startswith("["):
                nums = [float(x) for x in FLOAT_RE.findall(line)]
                if nums:
                    current.append(nums)
                if len(current) == 4:
                    matrices.append(np.array(current, dtype=float))
                    current = []

    if len(matrices) < expected:
        print(f"警告: 仅解析到 {len(matrices)} 个变换矩阵")
    if centroid is None or scale is None:
        print("警告: 未找到全局质心或尺度，将直接使用原矩阵")

    return centroid, scale, matrices


def denormalize_transform(T, centroid, scale):
    """将归一化坐标系的变换矩阵转换回原始尺度/质心坐标系。"""
    if centroid is None or scale is None:
        return T
    R = T[:3, :3]
    t = T[:3, 3]
    t_world = scale * t + centroid - R @ centroid
    Tw = np.eye(4)
    Tw[:3, :3] = R
    Tw[:3, 3] = t_world
    return Tw


def copy_pcds_to_temp(pcd_paths):
    temp_dir = tempfile.mkdtemp(prefix="pcd_")
    temp_paths = []
    for path in pcd_paths:
        if os.path.exists(path):
            dst = os.path.join(temp_dir, os.path.basename(path))
            shutil.copy2(path, dst)
            temp_paths.append(dst)
        else:
            print(f"文件不存在: {path}")
    return temp_dir, temp_paths


def load_point_clouds(pcd_paths):
    temp_dir, temp_paths = copy_pcds_to_temp(pcd_paths)
    pcds = []
    try:
        for p in temp_paths:
            try:
                pcd = o3d.io.read_point_cloud(p)
                pcds.append(pcd)
                print(f"读取 {os.path.basename(p)}: {len(pcd.points)} 个点")
            except Exception as e:
                print(f"读取 {p} 失败: {e}")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
    return pcds


def scatter_pcd(ax, pcd, color, max_points=15000):
    points = np.asarray(pcd.points)
    if points.size == 0:
        return
    if len(points) > max_points:
        idx = np.random.choice(len(points), max_points, replace=False)
        points = points[idx]
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=color, marker='.', s=1, alpha=0.6)


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = script_dir  # 默认与脚本同目录存放 3D_pcd*.pcd 和 transforms.txt

    pcd_files = [f"3D_pcd{i}.pcd" for i in range(7)]
    pcd_paths = [os.path.join(data_dir, f) for f in pcd_files]

    transforms_path = os.path.join(data_dir, "transforms.txt")
    centroid, scale, transforms_norm = parse_transforms(transforms_path, expected=len(pcd_files))
    if len(transforms_norm) == 0:
        print("未能解析到任何变换矩阵，退出")
        return

    # 将归一化坐标系的变换转换到原始坐标系
    transforms = [denormalize_transform(T, centroid, scale) for T in transforms_norm]

    pcds = load_point_clouds(pcd_paths)
    if not pcds:
        print("未加载到任何点云，退出")
        return

    colors = ['red', 'green', 'blue', 'yellow', 'magenta', 'cyan', 'gray']

    # 构建每一步累积结果：0、01、012、…、0123456，最后一个是全部
    step_defs = []
    max_idx = min(len(pcds), len(transforms))
    for k in range(max_idx):
        title = f"Step{k}：累积到pcd{k}" if k > 0 else "Step0：pcd0"
        ids = list(range(k + 1))
        step_defs.append((title, ids))
    step_defs.append(("Final：全部", list(range(max_idx))))

    # 2x4 布局，最多展示前 7 步 + 最终
    fig = plt.figure(figsize=(22, 12))
    fig.suptitle('Registration Steps (2x4 Grid)', fontsize=16, fontweight='bold')

    for idx, (title, ids) in enumerate(step_defs[:8]):
        ax = fig.add_subplot(2, 4, idx + 1, projection='3d')

        # 合并当前步的点云并绘制
        for i in ids:
            if i >= len(pcds) or i >= len(transforms):
                continue
            pcd_t = copy.deepcopy(pcds[i])
            pcd_t.transform(transforms[i])
            scatter_pcd(ax, pcd_t, colors[i % len(colors)])

        ax.set_title(title, fontsize=12)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    
    font_path = "C:/Windows/Fonts/微软雅黑.ttc" 
    if os.path.exists(font_path):
        my_font = font_manager.FontProperties(fname=font_path)
        plt.rcParams['font.sans-serif'] = [my_font.get_name()]
    else:
        # 如果找不到，就用系统默认的黑体（可能还是方框）
        plt.rcParams['font.sans-serif'] = ['SimHei'] 
        print(f"Warning: Font not found at {font_path}. Chinese may not display correctly.")
    
    plt.rcParams['axes.unicode_minus'] = False # 解决负号显示问题
    main()
