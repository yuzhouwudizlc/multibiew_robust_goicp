import os
import sys
import tempfile
import shutil
import open3d as o3d
import numpy as np
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt

# 获取脚本所在目录
script_dir = os.path.dirname(os.path.abspath(__file__))

# 点云文件列表
pcd_files = [f"3D_pcd{i}.pcd" for i in range(7)]
pcd_paths = [os.path.join(script_dir, f) for f in pcd_files]

# 创建临时目录用于存放PCD文件副本
temp_dir = tempfile.mkdtemp(prefix="pcd_")
print(f"使用临时目录: {temp_dir}")

try:
    # 将PCD文件复制到临时目录（临时目录是英文路径）
    temp_pcd_paths = []
    for pcd_file, pcd_path in zip(pcd_files, pcd_paths):
        if os.path.exists(pcd_path):
            temp_path = os.path.join(temp_dir, pcd_file)
            shutil.copy2(pcd_path, temp_path)
            temp_pcd_paths.append(temp_path)
            print(f"复制 {pcd_file} 到临时目录")
        else:
            print(f"文件不存在: {pcd_path}")

    # 从临时目录读取点云
    pcds = []
    for i, temp_path in enumerate(temp_pcd_paths):
        try:
            pcd = o3d.io.read_point_cloud(temp_path)
            print(f"读取 {pcd_files[i]}: {len(pcd.points)} 个点")
            pcds.append(pcd)
        except Exception as e:
            print(f"读取 {pcd_files[i]} 出错: {e}")

    if not pcds:
        print("未找到任何点云文件!")
        exit(1)

    # 统计信息
    print("\n=== 点云统计信息 ===")
    for i, pcd in enumerate(pcds):
        print(f"PCD {i}: {len(pcd.points)} 个点")

    # 方法1: 使用 matplotlib 的子图显示 (2x4 网格)
    print("\n使用 Matplotlib 显示7个点云...")
    
    fig = plt.figure(figsize=(20, 12))
    fig.suptitle('Seven Point Clouds ', fontsize=16, fontweight='bold')
    
    colors_list = ['red', 'green', 'blue', 'yellow', 'magenta', 'cyan', 'gray']
    
    for idx, (pcd, color, name) in enumerate(zip(pcds, colors_list, pcd_files)):
        ax = fig.add_subplot(2, 4, idx + 1, projection='3d')
        
        if len(pcd.points) > 0:
            points = np.asarray(pcd.points)
            # 为了性能，如果点太多就采样
            if len(points) > 10000:
                sample_indices = np.random.choice(len(points), 10000, replace=False)
                points = points[sample_indices]
            
            ax.scatter(points[:, 0], points[:, 1], points[:, 2], 
                      c=color, marker='.', s=1, alpha=0.6)
        
        ax.set_title(name, fontsize=12)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.grid(True, alpha=0.3)
    
    # 第8个位置显示所有点云合并
    ax = fig.add_subplot(2, 4, 8, projection='3d')
    for pcd, color in zip(pcds, colors_list):
        if len(pcd.points) > 0:
            points = np.asarray(pcd.points)
            if len(points) > 10000:
                sample_indices = np.random.choice(len(points), 5000, replace=False)
                points = points[sample_indices]
            ax.scatter(points[:, 0], points[:, 1], points[:, 2], 
                      c=color, marker='.', s=0.5, alpha=0.4)
    
    ax.set_title('All Combined', fontsize=12)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print("\n可视化完成!")

finally:
    # 清理临时文件夹
    shutil.rmtree(temp_dir, ignore_errors=True)
    print(f"\n清理临时文件夹: {temp_dir}")



