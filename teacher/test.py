import open3d as o3d
import numpy as np
import os
import tempfile
import shutil
import copy
import csv
from datetime import datetime

# ============================================================
# CSV 结果记录器
# ============================================================
class RegistrationLogger:
    """记录配准结果到 CSV 文件"""
    def __init__(self, output_dir):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.csv_path = os.path.join(output_dir, "comparison_summary.csv")
        self.records = []
        
    def log(self, view_idx, mode, fitness, rmse, transformation, 
            source_points, target_points, voxel_size):
        """记录一次配准结果"""
        # 计算额外指标
        R = transformation[:3, :3]
        angle_rad = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
        angle_deg = np.degrees(angle_rad)
        
        # 估算 overlap_ratio（使用 fitness 作为近似）
        overlap_ratio = fitness
        
        # 计算 SSE（近似）
        sse = rmse * rmse * source_points * fitness if fitness > 0 else 0
        
        record = {
            'view': view_idx,
            'mode': mode,
            'fitness': fitness,
            'rmse': rmse,
            'sse': sse,
            'overlap_ratio': overlap_ratio,
            'angle_deg': angle_deg,
            'source_points': source_points,
            'target_points': target_points
        }
        self.records.append(record)
        
        # 每次记录后自动保存（防止中途退出丢失）
        self._auto_save()
        
    def _auto_save(self):
        """每次记录后自动保存"""
        if not self.records:
            return
        with open(self.csv_path, 'w', newline='', encoding='utf-8') as f:
            fieldnames = ['view', 'mode', 'fitness', 'rmse', 'sse', 
                         'overlap_ratio', 'angle_deg', 'source_points', 'target_points']
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for record in self.records:
                writer.writerow(record)
        
    def save(self):
        """保存到 CSV"""
        if not self.records:
            return
            
        with open(self.csv_path, 'w', newline='', encoding='utf-8') as f:
            fieldnames = ['view', 'mode', 'fitness', 'rmse', 'sse', 
                         'overlap_ratio', 'angle_deg', 'source_points', 'target_points']
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for record in self.records:
                writer.writerow(record)
        print(f"\n[CSV] 结果已保存到: {self.csv_path}")
        
    def print_summary(self):
        """打印汇总"""
        print("\n" + "="*60)
        print("配准结果汇总 (Open3D)")
        print("="*60)
        print(f"{'View':<6} {'Mode':<25} {'Fitness':<10} {'RMSE':<10} {'Angle':<10}")
        print("-"*60)
        for r in self.records:
            print(f"{r['view']:<6} {r['mode']:<25} {r['fitness']:<10.4f} {r['rmse']:<10.6f} {r['angle_deg']:<10.1f}°")
        
        avg_fitness = np.mean([r['fitness'] for r in self.records])
        avg_rmse = np.mean([r['rmse'] for r in self.records])
        print("-"*60)
        print(f"{'Avg':<6} {'':<25} {avg_fitness:<10.4f} {avg_rmse:<10.6f}")


def read_point_cloud_chinese_path(pcd_path):
    """解决 Open3D 无法读取中文路径的问题"""
    try:
        pcd = o3d.io.read_point_cloud(pcd_path)
        if len(pcd.points) > 0:
            return pcd
    except:
        pass
    
    temp_dir = tempfile.gettempdir()
    temp_path = os.path.join(temp_dir, "temp_pointcloud.pcd")
    shutil.copy2(pcd_path, temp_path)
    pcd = o3d.io.read_point_cloud(temp_path)
    try:
        os.remove(temp_path)
    except:
        pass
    return pcd

def write_point_cloud_chinese_path(pcd, pcd_path):
    """解决 Open3D 无法写入中文路径的问题"""
    temp_dir = tempfile.gettempdir()
    temp_path = os.path.join(temp_dir, "temp_output.pcd")
    o3d.io.write_point_cloud(temp_path, pcd)
    shutil.copy2(temp_path, pcd_path)
    try:
        os.remove(temp_path)
    except:
        pass
    return True

def normalize_point_cloud(pcd):
    """将点云归一化到以质心为原点，缩放到单位球"""
    points = np.asarray(pcd.points)
    centroid = points.mean(axis=0)
    points_centered = points - centroid
    scale = np.max(np.linalg.norm(points_centered, axis=1))
    points_normalized = points_centered / scale
    
    pcd_normalized = o3d.geometry.PointCloud()
    pcd_normalized.points = o3d.utility.Vector3dVector(points_normalized)
    
    return pcd_normalized, centroid, scale

def load_point_clouds(folder, num_views=7):
    """加载多个视角的点云"""
    pcds = []
    for i in range(num_views):
        pcd_path = os.path.join(folder, f"3D_pcd{i}.pcd")
        if os.path.exists(pcd_path):
            pcd = read_point_cloud_chinese_path(pcd_path)
            print(f"Loaded pcd{i}: {len(pcd.points)} points")
            pcds.append(pcd)
    return pcds

def analyze_point_clouds(pcds):
    """分析点云"""
    print("\n" + "="*50)
    print("点云分析")
    print("="*50)
    for i, pcd in enumerate(pcds):
        points = np.asarray(pcd.points)
        print(f"点云 {i}: {len(points):,} 点 | "
              f"X:[{points[:,0].min():.1f}, {points[:,0].max():.1f}] "
              f"Y:[{points[:,1].min():.1f}, {points[:,1].max():.1f}] "
              f"Z:[{points[:,2].min():.1f}, {points[:,2].max():.1f}]")

def preprocess_point_cloud(pcd, voxel_size):
    """预处理：下采样 + 法向量 + FPFH"""
    pcd_down = pcd.voxel_down_sample(voxel_size)
    
    pcd_down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30))
    
    pcd_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd_down,
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 5, max_nn=100))
    
    return pcd_down, pcd_fpfh

def pairwise_registration_robust(source, target, voxel_size):
    """
    鲁棒的成对配准：
    1. FPFH + RANSAC 粗配准
    2. 多轮ICP精配准（从宽松到严格）
    3. 如果RANSAC失败，尝试多种初始化
    """
    # 预处理
    source_down, source_fpfh = preprocess_point_cloud(source, voxel_size)
    target_down, target_fpfh = preprocess_point_cloud(target, voxel_size)
    
    distance_threshold = voxel_size * 2.5
    
    # RANSAC 粗配准（多次尝试，取最好结果）
    best_ransac = None
    best_fitness = 0
    
    for attempt in range(3):
        result_ransac = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
            source_down, target_down, source_fpfh, target_fpfh,
            mutual_filter=(attempt == 0),  # 第一次用mutual filter，后面不用
            max_correspondence_distance=distance_threshold * (1 + attempt * 0.5),
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
            ransac_n=4,
            checkers=[
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(distance_threshold * (1 + attempt * 0.5))
            ],
            criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(4000000, 500))
        
        if result_ransac.fitness > best_fitness:
            best_fitness = result_ransac.fitness
            best_ransac = result_ransac
        
        if best_fitness > 0.6:  # 足够好就停止
            break
    
    print(f"    RANSAC: fitness={best_ransac.fitness:.4f}, rmse={best_ransac.inlier_rmse:.4f}")
    
    # 如果RANSAC效果差，尝试用单位矩阵和几种旋转作为初始化
    if best_ransac.fitness < 0.5:
        print(f"    [WARNING] RANSAC fitness低，尝试多种初始化...")
        
        init_transforms = [
            best_ransac.transformation,  # RANSAC结果
            np.eye(4),  # 单位矩阵
        ]
        
        # 添加绕Y轴旋转的初始化（因为多视角扫描通常是绕Y轴旋转）
        for angle in [np.pi/6, np.pi/4, np.pi/3, np.pi/2, -np.pi/6, -np.pi/4, -np.pi/3]:
            R = np.array([
                [np.cos(angle), 0, np.sin(angle), 0],
                [0, 1, 0, 0],
                [-np.sin(angle), 0, np.cos(angle), 0],
                [0, 0, 0, 1]
            ])
            init_transforms.append(R)
        
        best_icp_fitness = 0
        best_icp_transform = best_ransac.transformation
        
        for init_T in init_transforms:
            result_test = o3d.pipelines.registration.registration_icp(
                source_down, target_down,
                distance_threshold * 2,
                init_T,
                o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100))
            
            if result_test.fitness > best_icp_fitness:
                best_icp_fitness = result_test.fitness
                best_icp_transform = result_test.transformation
        
        print(f"    多初始化最佳ICP: fitness={best_icp_fitness:.4f}")
        current_transform = best_icp_transform
    else:
        current_transform = best_ransac.transformation
    
    # 多轮ICP，逐步收紧阈值
    thresholds = [distance_threshold, distance_threshold * 0.5, distance_threshold * 0.25]
    
    for i, thresh in enumerate(thresholds):
        result_icp = o3d.pipelines.registration.registration_icp(
            source_down, target_down, 
            thresh,
            current_transform,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50))
        current_transform = result_icp.transformation
        print(f"    ICP round {i+1} (thresh={thresh:.4f}): fitness={result_icp.fitness:.4f}, rmse={result_icp.inlier_rmse:.4f}")
    
    # 最后一轮 Point-to-Plane（如果fitness够高）
    if result_icp.fitness > 0.5:
        result_final = o3d.pipelines.registration.registration_icp(
            source_down, target_down,
            thresholds[-1],
            current_transform,
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50))
        print(f"    ICP-P2Plane: fitness={result_final.fitness:.4f}, rmse={result_final.inlier_rmse:.4f}")
        current_transform = result_final.transformation
        final_fitness = result_final.fitness
    else:
        final_fitness = result_icp.fitness
    
    # 计算信息矩阵
    information = o3d.pipelines.registration.get_information_matrix_from_point_clouds(
        source_down, target_down, voxel_size * 1.5, current_transform)
    
    return current_transform, information, final_fitness

def visualize_pair(source, target, transformation, title=""):
    """可视化两个点云的配准结果"""
    source_temp = copy.deepcopy(source)
    target_temp = copy.deepcopy(target)
    
    source_temp.paint_uniform_color([1, 0, 0])  # 红色
    target_temp.paint_uniform_color([0, 1, 0])  # 绿色
    
    source_temp.transform(transformation)
    
    print(f"\n显示: {title} (红=source变换后, 绿=target)")
    print("按 Q 继续...")
    o3d.visualization.draw_geometries([source_temp, target_temp],
                                       window_name=title,
                                       width=1280, height=720)

def sequential_registration(pcds, voxel_size, visualize_each=True, logger=None):
    """
    顺序配准：以第一个点云为基准，依次配准后续点云
    返回每个点云到第一个点云坐标系的绝对变换
    """
    n_pcds = len(pcds)
    
    # 存储绝对变换（相对于第一个点云坐标系）
    absolute_transforms = [np.eye(4)]  # 第一个点云的变换是单位矩阵
    
    # 存储每对配准的详细信息
    pairwise_results = []
    
    # 累积参考点云（在第一个点云的坐标系下）
    accumulated = copy.deepcopy(pcds[0])
    
    # 记录前一个有效变换的累积旋转角度（用于检测异常）
    prev_total_angle = 0
    
    print("\n" + "="*50)
    print("顺序配准 (每个点云配准到累积点云)")
    print("="*50)
    
    for i in range(1, n_pcds):
        print(f"\n配准点云 {i} -> 累积点云 (0~{i-1})")
        
        # 配准当前点云到累积点云
        transformation, information, fitness = pairwise_registration_robust(
            pcds[i], accumulated, voxel_size)
        
        # 记录配准方法
        mode = "FPFH+RANSAC+ICP"
        final_rmse = 0.0
        
        # 检查变换是否合理
        R = transformation[:3, :3]
        angle = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
        angle_deg = np.degrees(angle)
        
        # 检测异常：旋转角度突变超过90度
        is_suspicious = False
        if angle_deg > 90:
            print(f"    [WARNING] 旋转角度={angle_deg:.1f}°，可能翻转错误！")

            is_suspicious = True
        
        # 如果配准质量差或变换异常，尝试多种策略
        if fitness < 0.5 or is_suspicious:
            print(f"    [RETRY] 尝试改进配准...")
            
            best_transform = transformation
            best_fitness = fitness
            best_angle = angle_deg
            
            # 策略1：只配准到前一个点云（而非累积点云）
            if i > 1:
                prev_pcd = copy.deepcopy(pcds[i-1])
                prev_pcd.transform(absolute_transforms[i-1])
                
                T2, _, f2 = pairwise_registration_robust(pcds[i], prev_pcd, voxel_size)
                R2 = T2[:3, :3]
                a2 = np.degrees(np.arccos(np.clip((np.trace(R2) - 1) / 2, -1, 1)))
                
                # 如果角度更合理或fitness更高
                if (a2 < 90 and f2 > best_fitness * 0.8) or (is_suspicious and a2 < 90):
                    print(f"    策略1(配准到前一帧): fitness={f2:.4f}, 角度={a2:.1f}°")
                    if a2 < best_angle or f2 > best_fitness:
                        best_transform = T2
                        best_fitness = f2
                        best_angle = a2
            
            # 策略2：尝试不同的初始旋转
            for init_angle in [0, np.pi/4, np.pi/2, -np.pi/4, -np.pi/2]:
                R_init = np.array([
                    [np.cos(init_angle), 0, np.sin(init_angle)],
                    [0, 1, 0],
                    [-np.sin(init_angle), 0, np.cos(init_angle)]
                ])
                T_init = np.eye(4)
                T_init[:3, :3] = R_init
                
                source_down = pcds[i].voxel_down_sample(voxel_size)
                target_down = accumulated.voxel_down_sample(voxel_size)
                source_down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size*2, max_nn=30))
                target_down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size*2, max_nn=30))
                
                result = o3d.pipelines.registration.registration_icp(
                    source_down, target_down,
                    voxel_size * 3, T_init,
                    o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                    o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100))
                
                R_test = result.transformation[:3, :3]
                a_test = np.degrees(np.arccos(np.clip((np.trace(R_test) - 1) / 2, -1, 1)))
                
                if result.fitness > best_fitness and a_test < 90:
                    print(f"    策略2(初始旋转{np.degrees(init_angle):.0f}°): fitness={result.fitness:.4f}, 角度={a_test:.1f}°")
                    best_transform = result.transformation
                    best_fitness = result.fitness
                    best_angle = a_test
            
            transformation = best_transform
            fitness = best_fitness
            angle_deg = best_angle
            mode = "MultiInit+ICP"
            print(f"    最终选择: fitness={fitness:.4f}, 角度={angle_deg:.1f}°")
        
        absolute_transforms.append(transformation)
        
        # 计算最终 RMSE（在当前变换下）
        source_down = pcds[i].voxel_down_sample(voxel_size)
        target_down = accumulated.voxel_down_sample(voxel_size)
        eval_result = o3d.pipelines.registration.evaluate_registration(
            source_down, target_down, voxel_size * 2.5, transformation)
        final_rmse = eval_result.inlier_rmse
        
        # 记录到 logger
        if logger is not None:
            logger.log(
                view_idx=i,
                mode=mode,
                fitness=fitness,
                rmse=final_rmse,
                transformation=transformation,
                source_points=len(pcds[i].points),
                target_points=len(accumulated.points),
                voxel_size=voxel_size
            )
        
        # 保存配准结果
        pairwise_results.append({
            'view': i,
            'fitness': fitness,
            'rmse': final_rmse,
            'angle_deg': angle_deg,
            'mode': mode
        })
        
        if visualize_each:
            visualize_pair(pcds[i], accumulated, transformation, 
                          f"Point Cloud {i} -> Accumulated (fitness={fitness:.4f}, angle={angle_deg:.1f}°)")
        
        # 只有配准质量好且角度合理的才加入累积点云
        if fitness > 0.4 and angle_deg < 90:
            pcd_transformed = copy.deepcopy(pcds[i])
            pcd_transformed.transform(transformation)
            accumulated += pcd_transformed
            accumulated = accumulated.voxel_down_sample(voxel_size * 0.5)
            print(f"  [OK] 已加入累积点云，现有 {len(accumulated.points):,} 点")
        else:
            print(f"  [SKIP] fitness={fitness:.4f}, 角度={angle_deg:.1f}°，不加入累积点云")
    
    return absolute_transforms, pairwise_results

def refine_all_transformations(pcds, initial_transforms, voxel_size):
    """
    全局精配准：使用 Multiway ICP 优化所有变换
    """
    print("\n" + "="*50)
    print("全局精配准 (Pose Graph Optimization)")
    print("="*50)
    
    n_pcds = len(pcds)
    
    # 构建位姿图
    pose_graph = o3d.pipelines.registration.PoseGraph()
    
    # 添加节点
    for i, T in enumerate(initial_transforms):
        pose_graph.nodes.append(o3d.pipelines.registration.PoseGraphNode(T))
    
    # 添加边（相邻帧）
    for i in range(n_pcds - 1):
        # 计算相对变换 T_i^{-1} * T_{i+1}
        T_relative = np.linalg.inv(initial_transforms[i]) @ initial_transforms[i+1]
        
        source_down, _ = preprocess_point_cloud(pcds[i+1], voxel_size)
        target_down, _ = preprocess_point_cloud(pcds[i], voxel_size)
        
        information = o3d.pipelines.registration.get_information_matrix_from_point_clouds(
            source_down, target_down, voxel_size * 1.5, T_relative)
        
        pose_graph.edges.append(o3d.pipelines.registration.PoseGraphEdge(
            i, i+1, T_relative, information, uncertain=False))
    
    # 全局优化
    option = o3d.pipelines.registration.GlobalOptimizationOption(
        max_correspondence_distance=voxel_size * 1.5,
        edge_prune_threshold=0.25,
        reference_node=0)
    
    o3d.pipelines.registration.global_optimization(
        pose_graph,
        o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt(),
        o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria(),
        option)
    
    # 提取优化后的变换
    refined_transforms = [pose_graph.nodes[i].pose for i in range(n_pcds)]
    
    return refined_transforms

def merge_point_clouds(pcds, transformations, voxel_size):
    """合并点云"""
    colors = [
        [1, 0.2, 0.2],    # 红
        [0.2, 1, 0.2],    # 绿
        [0.2, 0.2, 1],    # 蓝
        [1, 1, 0.2],      # 黄
        [1, 0.2, 1],      # 紫
        [0.2, 1, 1],      # 青
        [0.7, 0.7, 0.7],  # 灰
    ]
    
    merged = o3d.geometry.PointCloud()
    for i, (pcd, T) in enumerate(zip(pcds, transformations)):
        pcd_temp = pcd.voxel_down_sample(voxel_size * 0.5)
        pcd_temp.transform(T)
        pcd_temp.paint_uniform_color(colors[i % len(colors)])
        merged += pcd_temp
    
    return merged

def remove_outliers(pcd, method="statistical", **kwargs):
    """
    去除离群点/噪点
    method: "statistical" 或 "radius"
    """
    if method == "statistical":
        # 统计滤波：基于每个点的邻域统计
        nb_neighbors = kwargs.get("nb_neighbors", 20)
        std_ratio = kwargs.get("std_ratio", 2.0)
        
        cl, ind = pcd.remove_statistical_outlier(
            nb_neighbors=nb_neighbors,
            std_ratio=std_ratio)
        
        removed = len(pcd.points) - len(cl.points)
        print(f"  统计滤波: 移除 {removed} 个噪点 ({removed/len(pcd.points)*100:.1f}%)")
        return cl
    
    elif method == "radius":
        # 半径滤波：指定半径内必须有足够多的邻居
        nb_points = kwargs.get("nb_points", 16)
        radius = kwargs.get("radius", 0.05)
        
        cl, ind = pcd.remove_radius_outlier(
            nb_points=nb_points,
            radius=radius)
        
        removed = len(pcd.points) - len(cl.points)
        print(f"  半径滤波: 移除 {removed} 个噪点 ({removed/len(pcd.points)*100:.1f}%)")
        return cl
    
    return pcd

def evaluate_registration_quality(pcds, transformations, voxel_size):
    """
    评估整体配准质量
    返回多个指标
    """
    print("\n" + "="*50)
    print("配准质量评估")
    print("="*50)
    
    # 1. 变换合理性检查
    print("\n--- 变换矩阵分析 ---")
    for i, T in enumerate(transformations):
        R = T[:3, :3]
        t = T[:3, 3]
        
        # 检查旋转矩阵是否正交
        det = np.linalg.det(R)
        ortho_error = np.linalg.norm(R @ R.T - np.eye(3))
        
        # 提取旋转角度
        angle = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
        angle_deg = np.degrees(angle)
        
        # 平移量
        trans_norm = np.linalg.norm(t)
        
        print(f"  点云 {i}: 旋转={angle_deg:.1f}°, 平移={trans_norm:.4f}, det(R)={det:.4f}")
        
        if ortho_error > 0.01:
            print(f"    [WARNING] 旋转矩阵不正交，误差={ortho_error:.4f}")
    
    # 2. 重叠区域分析
    print("\n--- 相邻点云重叠度 ---")
    overlap_scores = []
    
    for i in range(len(pcds) - 1):
        pcd1 = copy.deepcopy(pcds[i])
        pcd2 = copy.deepcopy(pcds[i+1])
        
        pcd1.transform(transformations[i])
        pcd2.transform(transformations[i+1])
        
        pcd1_down = pcd1.voxel_down_sample(voxel_size)
        pcd2_down = pcd2.voxel_down_sample(voxel_size)
        
        # 计算重叠度
        dists = np.asarray(pcd1_down.compute_point_cloud_distance(pcd2_down))
        overlap = np.sum(dists < voxel_size * 2) / len(dists)
        overlap_scores.append(overlap)
        
        status = "✓" if overlap > 0.3 else "✗"
        print(f"  {i} <-> {i+1}: {overlap*100:.1f}% {status}")
    
    avg_overlap = np.mean(overlap_scores)
    print(f"  平均重叠度: {avg_overlap*100:.1f}%")
    
    # 3. 配准误差估计
    print("\n--- 配准误差 (RMSE) ---")
    rmse_scores = []
    
    for i in range(len(pcds) - 1):
        pcd1 = copy.deepcopy(pcds[i])
        pcd2 = copy.deepcopy(pcds[i+1])
        
        pcd1.transform(transformations[i])
        pcd2.transform(transformations[i+1])
        
        pcd1_down = pcd1.voxel_down_sample(voxel_size)
        pcd2_down = pcd2.voxel_down_sample(voxel_size)
        
        # 找对应点计算RMSE
        dists = np.asarray(pcd1_down.compute_point_cloud_distance(pcd2_down))
        valid_dists = dists[dists < voxel_size * 3]
        
        if len(valid_dists) > 0:
            rmse = np.sqrt(np.mean(valid_dists**2))
            rmse_scores.append(rmse)
            status = "✓" if rmse < voxel_size else "✗"
            print(f"  {i} <-> {i+1}: RMSE={rmse:.6f} {status}")
    
    avg_rmse = np.mean(rmse_scores) if rmse_scores else 0
    print(f"  平均RMSE: {avg_rmse:.6f}")
    
    # 4. 总体评分
    print("\n--- 总体评估 ---")
    quality_score = (avg_overlap * 50 + (1 - min(avg_rmse / voxel_size, 1)) * 50)
    
    if quality_score >= 80:
        grade = "优秀 ★★★★★"
    elif quality_score >= 60:
        grade = "良好 ★★★★"
    elif quality_score >= 40:
        grade = "一般 ★★★"
    else:
        grade = "较差 ★★"
    
    print(f"  配准质量评分: {quality_score:.1f}/100 - {grade}")
    
    return {
        "overlap_scores": overlap_scores,
        "rmse_scores": rmse_scores,
        "avg_overlap": avg_overlap,
        "avg_rmse": avg_rmse,
        "quality_score": quality_score
    }

def main():
    folder = r"c:\Users\Administrator\Desktop\毕业论文\点云汇总\GOICP\Go-ICP\data\teacher"
    
    # 1. 加载点云
    print("="*50)
    print("加载点云")
    print("="*50)
    pcds_original = load_point_clouds(folder, num_views=7)
    
    if len(pcds_original) < 2:
        print("需要至少2个点云文件")
        return
    
    # 2. 分析点云
    analyze_point_clouds(pcds_original)
    
    # 3. 归一化点云（关键步骤！）
    print("\n" + "="*50)
    print("归一化点云到单位球")
    print("="*50)
    
    # 计算所有点云的全局质心和尺度
    all_points = np.vstack([np.asarray(pcd.points) for pcd in pcds_original])
    global_centroid = all_points.mean(axis=0)
    all_points_centered = all_points - global_centroid
    global_scale = np.max(np.linalg.norm(all_points_centered, axis=1))
    
    print(f"全局质心: {global_centroid}")
    print(f"全局尺度: {global_scale:.2f}")
    
    # 归一化所有点云
    pcds_normalized = []
    for pcd in pcds_original:
        points = np.asarray(pcd.points)
        points_normalized = (points - global_centroid) / global_scale
        pcd_norm = o3d.geometry.PointCloud()
        pcd_norm.points = o3d.utility.Vector3dVector(points_normalized)
        pcds_normalized.append(pcd_norm)
    
    # 4. 设置参数 - 增大voxel_size
    voxel_size = 0.01  # 稍微减小，获得更精细的配准
    print(f"\n使用 voxel_size: {voxel_size}")
    
    # 创建日志记录器（保存到脚本所在目录）
    script_dir = os.path.dirname(os.path.abspath(__file__))
    logger = RegistrationLogger(script_dir)
    print(f"日志将保存到: {logger.csv_path}")
    
    # 5. 顺序配准（设置 visualize_each=True 可以查看每步结果）
    transformations, pairwise_results = sequential_registration(pcds_normalized, voxel_size, visualize_each=True, logger=logger)
    
    # 保存配准结果到CSV
    logger.save()
    logger.print_summary()
    
    # 6. 直接使用顺序配准的结果（跳过全局优化，因为累积配准本身效果好）
    print("\n" + "="*50)
    print("合并点云 (使用顺序配准结果)")
    print("="*50)
    
    # 先可视化归一化空间的结果
    merged_normalized = merge_point_clouds(pcds_normalized, transformations, voxel_size)
    print(f"合并后点云: {len(merged_normalized.points):,} 点")
    
    # 7. 评估配准质量
    quality_metrics = evaluate_registration_quality(pcds_normalized, transformations, voxel_size)
    
    # 8. 去除噪点
    print("\n" + "="*50)
    print("噪点去除")
    print("="*50)
    
    # 先用统计滤波去除离散噪点
    merged_filtered = remove_outliers(merged_normalized, method="statistical", 
                                       nb_neighbors=30, std_ratio=2.0)
    
    # 再用半径滤波去除稀疏区域
    merged_filtered = remove_outliers(merged_filtered, method="radius",
                                       nb_points=10, radius=voxel_size * 3)
    
    print(f"滤波后点云: {len(merged_filtered.points):,} 点")
    
    # 9. 反归一化回原始尺度
    points_merged = np.asarray(merged_filtered.points)
    points_original_scale = points_merged * global_scale + global_centroid
    
    merged_final = o3d.geometry.PointCloud()
    merged_final.points = o3d.utility.Vector3dVector(points_original_scale)
    merged_final.colors = merged_filtered.colors
    
    # 10. 保存结果
    output_path = os.path.join(folder, "merged_multiview.pcd")
    write_point_cloud_chinese_path(merged_final, output_path)
    print(f"\n保存到: {output_path}")
    
    # 也保存未滤波版本供对比
    points_unfiltered = np.asarray(merged_normalized.points) * global_scale + global_centroid
    merged_unfiltered = o3d.geometry.PointCloud()
    merged_unfiltered.points = o3d.utility.Vector3dVector(points_unfiltered)
    merged_unfiltered.colors = merged_normalized.colors
    output_unfiltered = os.path.join(folder, "merged_multiview_unfiltered.pcd")
    write_point_cloud_chinese_path(merged_unfiltered, output_unfiltered)
    print(f"未滤波版本保存到: {output_unfiltered}")
    
    # 保存变换矩阵和质量报告
    transforms_path = os.path.join(folder, "transforms.txt")
    with open(transforms_path, 'w', encoding='utf-8') as f:
        f.write(f"Global Centroid: {global_centroid}\n")
        f.write(f"Global Scale: {global_scale}\n\n")
        
        f.write("="*50 + "\n")
        f.write("配准质量报告\n")
        f.write("="*50 + "\n")
        f.write(f"平均重叠度: {quality_metrics['avg_overlap']*100:.1f}%\n")
        f.write(f"平均RMSE: {quality_metrics['avg_rmse']:.6f}\n")
        f.write(f"质量评分: {quality_metrics['quality_score']:.1f}/100\n\n")
        
        for i, T in enumerate(transformations):
            f.write(f"=== Point Cloud {i} ===\n")
            f.write(f"{T}\n\n")
    print(f"变换矩阵保存到: {transforms_path}")
    
    # 11. 可视化（显示滤波后的结果）
    print("\n" + "="*50)
    print("可视化结果")
    print("="*50)
    print("颜色说明: 红=pcd0, 绿=pcd1, 蓝=pcd2, 黄=pcd3, 紫=pcd4, 青=pcd5, 灰=pcd6")
    print("按 Q 关闭窗口")
    o3d.visualization.draw_geometries([merged_final],
                                       window_name="Multi-view Registration Result (Filtered)",
                                       width=1280, height=720)

if __name__ == "__main__":
    main()