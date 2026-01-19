/**
 * @file multiview_robust_goicp.cpp
 * @brief 多视角点云配准实现 - 基于 RobustGoICP
 */

#include "multiview_robust_goicp.h"

#include <cstdio>
#include <cstdarg>
#include <cstring>
#include <ctime>
#include <fstream>
#include <algorithm>
#include <unordered_map>
#include <cmath>
#include <iomanip>
#include <sstream>

// ============================================================
// Summary CSV writer (per pair)
// ============================================================
static void AppendComparisonSummaryCSV(
    const std::string& outputDir,
    int viewIndex,
    const char* mode,
    float energy,
    float fitness,
    const RobustGoICP::EvalMetrics& metrics)
{
    const std::string csvPath = outputDir + "/comparison_summary.csv";

    bool needHeader = true;
    {
        std::ifstream ifs(csvPath.c_str());
        needHeader = !ifs.good() || (ifs.peek() == std::ifstream::traits_type::eof());
    }

    std::ofstream ofs(csvPath.c_str(), std::ios::app);
    if (!ofs.is_open()) return;

    if (needHeader)
    {
        ofs << "view,mode,energy,fitness,rmse,sse,overlap_ratio,inlier_rmse,bbox_diag,tau,inlier_k,N\n";
    }

    ofs << viewIndex << ","
        << (mode ? mode : "") << ","
        << std::fixed << std::setprecision(6)
        << energy << ","
        << fitness << ","
        << metrics.rmse << ","
        << metrics.sse << ","
        << metrics.inlierRatio << ","
        << metrics.inlierRMSE << ","
        << metrics.bboxDiag << ","
        << metrics.tau << ","
        << metrics.inlierK << ","
        << metrics.N
        << "\n";
}

#ifdef _WIN32
  #include <direct.h>
  #define MKDIR(path) _mkdir(path)
#else
  #include <sys/stat.h>
  #define MKDIR(path) mkdir(path, 0755)
#endif

// PCL headers (if available)
#ifdef HAVE_PCL
  #include <pcl/point_types.h>
  #include <pcl/point_cloud.h>
  #include <pcl/filters/voxel_grid.h>
  #include <pcl/features/normal_3d.h>
  #include <pcl/features/fpfh.h>
  #include <pcl/registration/icp.h>
  #include <pcl/registration/ia_ransac.h>
  #include <pcl/registration/ndt.h>
  #include <pcl/registration/gicp.h>
  #include <pcl/search/kdtree.h>
#endif

// nanoflann for KD-Tree accelerated energy computation
#include "core/nanoflann.hpp"

// ============================================================
// KD-Tree 适配器结构（用于 ComputeTotalEnergy 加速）
// 必须在全局作用域定义，因为包含模板成员函数
// ============================================================
struct PointCloud3D_Adapter
{
    std::vector<float> x, y, z;
    
    inline size_t kdtree_get_point_count() const { return x.size(); }
    
    inline float kdtree_get_pt(const size_t idx, int dim) const
    {
        if (dim == 0) return x[idx];
        if (dim == 1) return y[idx];
        return z[idx];
    }
    
    // nanoflann 要求的距离计算函数：计算 query 点到云中第 idx_p2 个点的平方距离
    template <class T>
    inline T kdtree_distance(const T* p1, const size_t idx_p2, size_t /*size*/) const
    {
        const T d0 = p1[0] - static_cast<T>(x[idx_p2]);
        const T d1 = p1[1] - static_cast<T>(y[idx_p2]);
        const T d2 = p1[2] - static_cast<T>(z[idx_p2]);
        return d0 * d0 + d1 * d1 + d2 * d2;
    }
    
    template <class BBOX>
    bool kdtree_get_bbox(BBOX&) const { return false; }
};

typedef nanoflann::KDTreeSingleIndexAdaptor<
    nanoflann::L2_Simple_Adaptor<float, PointCloud3D_Adapter>,
    PointCloud3D_Adapter,
    3
> KDTree3D_Multiview;

#ifdef HAVE_PCL
// ============================================================
// Lightweight KD-based overlap/fitness evaluation (Open3D-like)
// - fitness: inlier ratio under distance threshold tau
// - rmse: RMSE over inliers under tau
// Used to gate Point-to-Plane polishing in warm-start.
// ============================================================
struct KdInlierEval
{
    int N = 0;
    int inlierK = 0;
    float inlierRatio = 0.0f;
    float inlierRMSE = 0.0f;
};

static Eigen::Matrix4f ToEigen4f(const Matrix& R, const Matrix& t)
{
    Eigen::Matrix4f T = Eigen::Matrix4f::Identity();
    T(0, 0) = R.val[0][0]; T(0, 1) = R.val[0][1]; T(0, 2) = R.val[0][2]; T(0, 3) = t.val[0][0];
    T(1, 0) = R.val[1][0]; T(1, 1) = R.val[1][1]; T(1, 2) = R.val[1][2]; T(1, 3) = t.val[1][0];
    T(2, 0) = R.val[2][0]; T(2, 1) = R.val[2][1]; T(2, 2) = R.val[2][2]; T(2, 3) = t.val[2][0];
    return T;
}

static void FromEigen4f(const Eigen::Matrix4f& T, Matrix& R, Matrix& t)
{
    R = Matrix::eye(3);
    t = Matrix::ones(3, 1) * 0;
    R.val[0][0] = T(0, 0); R.val[0][1] = T(0, 1); R.val[0][2] = T(0, 2);
    R.val[1][0] = T(1, 0); R.val[1][1] = T(1, 1); R.val[1][2] = T(1, 2);
    R.val[2][0] = T(2, 0); R.val[2][1] = T(2, 1); R.val[2][2] = T(2, 2);
    t.val[0][0] = T(0, 3);
    t.val[1][0] = T(1, 3);
    t.val[2][0] = T(2, 3);
}

static KdInlierEval EvaluateInliersKD_PCL(
    const pcl::PointCloud<pcl::PointXYZ>::Ptr& src,
    const pcl::PointCloud<pcl::PointXYZ>::Ptr& tgt,
    const Eigen::Matrix4f& T,
    float tau)
{
    KdInlierEval e;
    if(!src || !tgt) return e;
    if(src->empty() || tgt->empty()) return e;
    if(!(tau > 0.0f)) return e;

    e.N = (int)src->size();

    pcl::search::KdTree<pcl::PointXYZ> tree;
    tree.setInputCloud(tgt);

    std::vector<int> nnIndex(1);
    std::vector<float> nnDist2(1);

    const float tau2 = tau * tau;
    double inlierSSE = 0.0;
    int inliers = 0;

    for(const auto& p : src->points)
    {
        Eigen::Vector4f hp(p.x, p.y, p.z, 1.0f);
        Eigen::Vector4f q = T * hp;
        pcl::PointXYZ qp(q[0], q[1], q[2]);

        if(tree.nearestKSearch(qp, 1, nnIndex, nnDist2) > 0)
        {
            const float d2 = nnDist2[0];
            if(d2 <= tau2)
            {
                ++inliers;
                inlierSSE += (double)d2;
            }
        }
    }

    e.inlierK = inliers;
    e.inlierRatio = (e.N > 0) ? ((float)inliers / (float)e.N) : 0.0f;
    e.inlierRMSE = (inliers > 0) ? (float)std::sqrt(inlierSSE / (double)inliers) : 0.0f;
    return e;
}

static Eigen::Matrix4f MultiStageICP_P2P(
    const pcl::PointCloud<pcl::PointXYZ>::Ptr& src,
    const pcl::PointCloud<pcl::PointXYZ>::Ptr& tgt,
    const Eigen::Matrix4f& initT,
    float baseThreshold)
{
    Eigen::Matrix4f T = initT;
    if(!src || !tgt) return T;
    if(src->empty() || tgt->empty()) return T;
    if(!(baseThreshold > 0.0f)) return T;

    // Mimic test.py: thresholds from loose -> strict
    const float thresholds[] = { baseThreshold * 2.0f, baseThreshold, baseThreshold * 0.5f };

    pcl::IterativeClosestPoint<pcl::PointXYZ, pcl::PointXYZ> icp;
    icp.setInputSource(src);
    icp.setInputTarget(tgt);
    icp.setTransformationEpsilon(1e-9);
    icp.setEuclideanFitnessEpsilon(1e-8);

    pcl::PointCloud<pcl::PointXYZ> aligned;
    for(float thr : thresholds)
    {
        icp.setMaximumIterations(50);
        icp.setMaxCorrespondenceDistance(thr);
        icp.align(aligned, T);
        if(icp.hasConverged())
            T = icp.getFinalTransformation();
        else
            break;
    }

    return T;
}

static Eigen::Matrix4f PolishWithPointToPlaneIfGood(
    const pcl::PointCloud<pcl::PointXYZ>::Ptr& srcDown,
    const pcl::PointCloud<pcl::PointXYZ>::Ptr& tgtDown,
    const Eigen::Matrix4f& initT,
    float p2pThreshold,
    float p2planeThreshold,
    float minInlierRatioGate)
{
    Eigen::Matrix4f T = initT;
    if(!srcDown || !tgtDown) return T;
    if(srcDown->empty() || tgtDown->empty()) return T;
    if(!(p2pThreshold > 0.0f) || !(p2planeThreshold > 0.0f)) return T;

    // First do multi-stage point-to-point ICP (stabilizes).
    T = MultiStageICP_P2P(srcDown, tgtDown, T, p2pThreshold);

    // Gate Point-to-Plane by KD inlier ratio under strict threshold.
    KdInlierEval pre = EvaluateInliersKD_PCL(srcDown, tgtDown, T, p2planeThreshold);
    if(pre.inlierRatio < minInlierRatioGate)
        return T;

    using PointT = pcl::PointXYZ;
    using NormalT = pcl::Normal;
    using PointNT = pcl::PointNormal;

    auto srcNormals = pcl::PointCloud<NormalT>::Ptr(new pcl::PointCloud<NormalT>);
    auto tgtNormals = pcl::PointCloud<NormalT>::Ptr(new pcl::PointCloud<NormalT>);

    pcl::NormalEstimation<PointT, NormalT> ne;
    pcl::search::KdTree<PointT>::Ptr tree(new pcl::search::KdTree<PointT>());
    ne.setSearchMethod(tree);
    // Radius tuned to threshold scale; avoid too small (unstable normals)
    ne.setRadiusSearch(std::max(p2planeThreshold * 2.0f, 0.005f));

    ne.setInputCloud(srcDown);
    ne.compute(*srcNormals);
    ne.setInputCloud(tgtDown);
    ne.compute(*tgtNormals);

    auto srcWithNormals = pcl::PointCloud<PointNT>::Ptr(new pcl::PointCloud<PointNT>);
    auto tgtWithNormals = pcl::PointCloud<PointNT>::Ptr(new pcl::PointCloud<PointNT>);
    pcl::concatenateFields(*srcDown, *srcNormals, *srcWithNormals);
    pcl::concatenateFields(*tgtDown, *tgtNormals, *tgtWithNormals);

    pcl::IterativeClosestPointWithNormals<PointNT, PointNT> icpP2Plane;
    icpP2Plane.setInputSource(srcWithNormals);
    icpP2Plane.setInputTarget(tgtWithNormals);
    icpP2Plane.setMaximumIterations(50);
    icpP2Plane.setMaxCorrespondenceDistance(p2planeThreshold);
    icpP2Plane.setTransformationEpsilon(1e-10);
    icpP2Plane.setEuclideanFitnessEpsilon(1e-9);

    pcl::PointCloud<PointNT> aligned;
    icpP2Plane.align(aligned, T);
    if(icpP2Plane.hasConverged())
        T = icpP2Plane.getFinalTransformation();

    return T;
}
#endif

// ============================================================
// 辅助函数：计算点云范围和自适应体素大小
// ============================================================
static void ComputePointCloudExtent(const std::vector<POINT3D>& points,
                                     float& minX, float& maxX,
                                     float& minY, float& maxY,
                                     float& minZ, float& maxZ,
                                     float& extent)
{
    minX = minY = minZ = 1e30f;
    maxX = maxY = maxZ = -1e30f;
    
    for (const auto& p : points)
    {
        if (p.x < minX) minX = p.x;
        if (p.y < minY) minY = p.y;
        if (p.z < minZ) minZ = p.z;
        if (p.x > maxX) maxX = p.x;
        if (p.y > maxY) maxY = p.y;
        if (p.z > maxZ) maxZ = p.z;
    }
    
    extent = std::max({maxX - minX, maxY - minY, maxZ - minZ});
}

// 简化版本：只返回 extent
static float ComputePointCloudExtent(const std::vector<POINT3D>& points)
{
    float minX, maxX, minY, maxY, minZ, maxZ, extent;
    ComputePointCloudExtent(points, minX, maxX, minY, maxY, minZ, maxZ, extent);
    return extent;
}

// 计算自适应体素大小（避免 VoxelGrid 溢出）
static float ComputeAdaptiveVoxelSize(const std::vector<POINT3D>& points, float ratio = 0.01f)
{
    float minX, maxX, minY, maxY, minZ, maxZ, extent;
    ComputePointCloudExtent(points, minX, maxX, minY, maxY, minZ, maxZ, extent);
    
    // 体素大小 = 点云范围 * ratio，限制在合理范围内
    float voxelSize = extent * ratio;
    voxelSize = std::max(0.001f, std::min(voxelSize, extent * 0.1f));  // 最小0.001，最大10%范围
    
    return voxelSize;
}

#ifdef HAVE_PCL
// PCL 版本的自适应体素大小计算
static float ComputeAdaptiveVoxelSizePCL(const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud, float ratio = 0.01f)
{
    if (!cloud || cloud->empty()) return 0.01f;
    
    float minX = 1e30f, maxX = -1e30f;
    float minY = 1e30f, maxY = -1e30f;
    float minZ = 1e30f, maxZ = -1e30f;
    
    for (const auto& p : cloud->points)
    {
        if (p.x < minX) minX = p.x;
        if (p.y < minY) minY = p.y;
        if (p.z < minZ) minZ = p.z;
        if (p.x > maxX) maxX = p.x;
        if (p.y > maxY) maxY = p.y;
        if (p.z > maxZ) maxZ = p.z;
    }
    
    float extent = std::max({maxX - minX, maxY - minY, maxZ - minZ});
    float voxelSize = extent * ratio;
    voxelSize = std::max(0.001f, std::min(voxelSize, extent * 0.1f));
    
    return voxelSize;
}
#endif

// ============================================================
// 构造/析构
// ============================================================

MultiviewRobustGoICP::MultiviewRobustGoICP()
{
}

MultiviewRobustGoICP::~MultiviewRobustGoICP()
{
    Clear();
}

void MultiviewRobustGoICP::Clear()
{
    pointClouds_.clear();
    normalizedClouds_.clear();
    transforms_.clear();
    preprocessInfos_.clear();
    accumulatedCloud_.clear();
    accumulatedPreprocessInfo_ = PreprocessInfo();
    lastWarmStartResults_.clear();
}

// ============================================================
// 配置
// ============================================================

void MultiviewRobustGoICP::SetConfig(const MultiviewConfig& config)
{
    config_ = config;
}

bool MultiviewRobustGoICP::LoadConfigFromFile(const std::string& configPath)
{
    std::ifstream ifs(configPath);
    if (!ifs.is_open())
    {
        PrintProgress("[ERROR] Cannot open config file: %s\n", configPath.c_str());
        return false;
    }
    
    std::string line;
    while (std::getline(ifs, line))
    {
        // 跳过注释和空行
        if (line.empty() || line[0] == '#') continue;
        
        size_t eqPos = line.find('=');
        if (eqPos == std::string::npos) continue;
        
        std::string key = line.substr(0, eqPos);
        std::string val = line.substr(eqPos + 1);
        
        // 去除空格
        key.erase(0, key.find_first_not_of(" \t"));
        key.erase(key.find_last_not_of(" \t") + 1);
        val.erase(0, val.find_first_not_of(" \t"));
        val.erase(val.find_last_not_of(" \t") + 1);
        
        // 解析配置项
        if (key == "MSEThresh") config_.MSEThresh = (float)atof(val.c_str());
        else if (key == "welschSigma") config_.welschSigma = (float)atof(val.c_str());
        else if (key == "robust_useL2") config_.robust_useL2 = (atoi(val.c_str()) != 0);
        else if (key == "trimFraction") config_.trimFraction = (float)atof(val.c_str());
        else if (key == "rotWidth") config_.rotWidth = (float)atof(val.c_str());
        else if (key == "transWidth") config_.transWidth = (float)atof(val.c_str());
        else if (key == "timeLimitSec") config_.timeLimitSec = atof(val.c_str());
        else if (key == "maxOuterPops") config_.maxOuterPops = atoll(val.c_str());
        else if (key == "maxInnerPops") config_.maxInnerPops = atoll(val.c_str());
        else if (key == "quickFailurePopThreshold") config_.quickFailurePopThreshold = atoll(val.c_str());
        else if (key == "quickFailureLBThreshold") config_.quickFailureLBThreshold = (float)atof(val.c_str());
        else if (key == "quickFailureGapMultiplier") config_.quickFailureGapMultiplier = (float)atof(val.c_str());
        else if (key == "dtSize") config_.dtSize = atoi(val.c_str());
        else if (key == "dtExpandFactor") config_.dtExpandFactor = (float)atof(val.c_str());
        else if (key == "useAccumulatedReference") config_.useAccumulatedReference = (atoi(val.c_str()) != 0);
        else if (key == "accumulateVoxelSize") config_.accumulateVoxelSize = (float)atof(val.c_str());
        else if (key == "minFitnessThreshold") config_.minFitnessThreshold = (float)atof(val.c_str());
        else if (key == "maxRotationDegrees") config_.maxRotationDegrees = (float)atof(val.c_str());
        else if (key == "skipBadRegistration") config_.skipBadRegistration = (atoi(val.c_str()) != 0);
        else if (key == "outputDir") config_.outputDir = val;
        else if (key == "saveIntermediateResults") config_.saveIntermediateResults = (atoi(val.c_str()) != 0);
        else if (key == "saveStepMergedCloud") config_.saveStepMergedCloud = (atoi(val.c_str()) != 0);
        else if (key == "stepMergedVoxelSize") config_.stepMergedVoxelSize = (float)atof(val.c_str());
        else if (key == "finalMergedVoxelSize") config_.finalMergedVoxelSize = (float)atof(val.c_str());
        else if (key == "finalMergedRemoveOutliers") config_.finalMergedRemoveOutliers = (atoi(val.c_str()) != 0);
        else if (key == "finalOutlierNbNeighbors") config_.finalOutlierNbNeighbors = atoi(val.c_str());
        else if (key == "finalOutlierStdRatio") config_.finalOutlierStdRatio = (float)atof(val.c_str());
        else if (key == "saveTransformedViewClouds") config_.saveTransformedViewClouds = (atoi(val.c_str()) != 0);
        else if (key == "verbose") config_.verbose = (atoi(val.c_str()) != 0);
        // === 新增配置项 ===
        else if (key == "objectiveType") config_.objectiveType = static_cast<ObjectiveType>(atoi(val.c_str()));
        else if (key == "truncatedL2_beta") config_.truncatedL2_beta = (float)atof(val.c_str());
        else if (key == "truncatedL2_cbar") config_.truncatedL2_cbar = (float)atof(val.c_str());
        else if (key == "enablePreprocessing") config_.enablePreprocessing = (atoi(val.c_str()) != 0);
        else if (key == "normalizeTargetScale") config_.normalizeTargetScale = (float)atof(val.c_str());
        else if (key == "enableHybridWarmStart") config_.enableHybridWarmStart = (atoi(val.c_str()) != 0);
        else if (key == "enableBnB") config_.enableBnB = (atoi(val.c_str()) != 0);
        else if (key == "enableAdaptiveBnBTrigger") config_.enableAdaptiveBnBTrigger = (atoi(val.c_str()) != 0);
        else if (key == "bnbTriggerFitnessThresh") config_.bnbTriggerFitnessThresh = (float)atof(val.c_str());
        else if (key == "bnbTriggerRmseThresh") config_.bnbTriggerRmseThresh = (float)atof(val.c_str());
        else if (key == "warmStartMethods") config_.warmStartMethods = atoi(val.c_str());
        else if (key == "warmStartTransBoxRatio") config_.warmStartTransBoxRatio = (float)atof(val.c_str());
        else if (key == "warmStartTransBoxMin") config_.warmStartTransBoxMin = (float)atof(val.c_str());
        // === 失败恢复策略配置 ===
        else if (key == "retryFitnessThreshold") config_.retryFitnessThreshold = (float)atof(val.c_str());
        else if (key == "accumulateMinFitness") config_.accumulateMinFitness = (float)atof(val.c_str());
        else if (key == "accumulateMaxAngle") config_.accumulateMaxAngle = (float)atof(val.c_str());
        else if (key == "enablePrevFrameFallback") config_.enablePrevFrameFallback = (atoi(val.c_str()) != 0);
        // === 后端优化配置 ===
        else if (key == "enablePoseGraphOptimization") config_.enablePoseGraphOptimization = (atoi(val.c_str()) != 0);
        else if (key == "pgoMaxIterations") config_.pgoMaxIterations = atoi(val.c_str());
        else if (key == "pgoConvergenceThreshold") config_.pgoConvergenceThreshold = (float)atof(val.c_str());
        // === Fitness 指标对齐配置 ===
        else if (key == "fitnessTauMultiplier") config_.fitnessTauMultiplier = (float)atof(val.c_str());
        else if (key == "fitnessVoxelSize") config_.fitnessVoxelSize = (float)atof(val.c_str());
        // === 预处理边界裕量配置 ===
        else if (key == "preprocessScaleMargin") config_.preprocessScaleMargin = (float)atof(val.c_str());
        // === 多种子BnB配置 ===
        else if (key == "enableMultiSeedBnB") config_.enableMultiSeedBnB = (atoi(val.c_str()) != 0);
        else if (key == "multiSeedRotWidth") config_.multiSeedRotWidth = (float)atof(val.c_str());
    }
    
    return true;
}

// ============================================================
// 点云加载
// ============================================================

int MultiviewRobustGoICP::LoadPointCloud(const std::string& filepath)
{
    std::ifstream ifs(filepath);
    if (!ifs.is_open())
    {
        PrintProgress("[ERROR] Cannot open point cloud file: %s\n", filepath.c_str());
        return -1;
    }
    
    std::vector<POINT3D> points;
    
    // 检测文件格式：PCD 或 TXT
    bool isPCD = (filepath.size() >= 4 && 
                  (filepath.substr(filepath.size() - 4) == ".pcd" ||
                   filepath.substr(filepath.size() - 4) == ".PCD"));
    
    if (isPCD)
    {
        // 解析 PCD 文件头
        std::string line;
        int numPoints = 0;
        bool dataStarted = false;
        
        while (std::getline(ifs, line))
        {
            // 跳过空行
            if (line.empty()) continue;
            
            // 解析 POINTS 字段获取点数
            if (line.substr(0, 6) == "POINTS")
            {
                sscanf(line.c_str(), "POINTS %d", &numPoints);
            }
            // DATA 行之后是实际数据
            else if (line.substr(0, 4) == "DATA")
            {
                dataStarted = true;
                break;
            }
        }
        
        if (!dataStarted || numPoints <= 0)
        {
            PrintProgress("[ERROR] Invalid PCD file format: %s\n", filepath.c_str());
            return -1;
        }
        
        points.reserve(numPoints);
        float x, y, z;
        while (ifs >> x >> y >> z)
        {
            POINT3D p;
            p.x = x;
            p.y = y;
            p.z = z;
            points.push_back(p);
        }
    }
    else
    {
        // TXT 格式：第一行是点数
        int N = 0;
        ifs >> N;
        
        if (N <= 0)
        {
            PrintProgress("[ERROR] Invalid point count in file: %s\n", filepath.c_str());
            return -1;
        }
        
        points.resize(N);
        for (int i = 0; i < N; ++i)
        {
            ifs >> points[i].x >> points[i].y >> points[i].z;
        }
    }
    
    if (points.empty())
    {
        PrintProgress("[ERROR] No points loaded from file: %s\n", filepath.c_str());
        return -1;
    }
    
    int idx = (int)pointClouds_.size();
    pointClouds_.push_back(std::move(points));
    
    // 初始化预处理信息
    PreprocessInfo preInfo;
    preprocessInfos_.push_back(preInfo);
    
    // 初始化归一化点云（稍后在RegisterAll中填充）
    normalizedClouds_.push_back(std::vector<POINT3D>());
    
    // 初始化对应的变换
    ViewTransform tf;
    tf.viewIndex = idx;
    tf.R = Matrix::eye(3);
    tf.t = Matrix::ones(3, 1) * 0;
    tf.R_original = Matrix::eye(3);
    tf.t_original = Matrix::ones(3, 1) * 0;
    tf.valid = false;
    transforms_.push_back(tf);
    
    PrintProgress("[MultiviewRobustGoICP] Loaded view %d: %d points from %s\n", 
                  idx, (int)pointClouds_[idx].size(), filepath.c_str());
    
    return idx;
}

int MultiviewRobustGoICP::LoadPointClouds(const std::string& folder,
                                           const std::string& pattern,
                                           int startIdx, int endIdx)
{
    int loaded = 0;
    
    for (int i = startIdx; i <= endIdx; ++i)
    {
        char filename[512];
        snprintf(filename, sizeof(filename), pattern.c_str(), i);
        
        std::string fullPath = folder;
        if (!fullPath.empty() && fullPath.back() != '/' && fullPath.back() != '\\')
            fullPath += "/";
        fullPath += filename;
        
        if (LoadPointCloud(fullPath) >= 0)
            loaded++;
    }
    
    PrintProgress("[MultiviewRobustGoICP] Loaded %d point clouds total\n", loaded);
    return loaded;
}

// ============================================================
// 核心配准
// ============================================================

int MultiviewRobustGoICP::RegisterAll(int referenceIdx)
{
    if (pointClouds_.empty())
    {
        PrintProgress("[ERROR] No point clouds loaded\n");
        return 0;
    }
    
    if (referenceIdx < 0 || referenceIdx >= (int)pointClouds_.size())
    {
        PrintProgress("[ERROR] Invalid reference index: %d\n", referenceIdx);
        return 0;
    }
    
    // 创建输出目录
    MKDIR(config_.outputDir.c_str());
    
    PrintProgress("\n========================================\n");
    PrintProgress("Multi-view Registration using RobustGoICP\n");
    PrintProgress("========================================\n");
    PrintProgress("Total views: %d\n", (int)pointClouds_.size());
    PrintProgress("Reference view: %d\n", referenceIdx);
    PrintProgress("Config: MSEThresh=%.6f, welschSigma=%.2f, useL2=%d\n",
                  config_.MSEThresh, config_.welschSigma, config_.robust_useL2);
    PrintProgress("Objective: %s\n", 
                  config_.objectiveType == ObjectiveType::L2 ? "L2 SSE" :
                  config_.objectiveType == ObjectiveType::Welsch ? "Welsch" : "Truncated L2");
    if (config_.objectiveType == ObjectiveType::TruncatedL2)
        PrintProgress("  TruncatedL2: beta=%.4f, cbar=%.2f\n", 
                      config_.truncatedL2_beta, config_.truncatedL2_cbar);
    PrintProgress("Preprocessing: %s\n", config_.enablePreprocessing ? "ON" : "OFF");
    PrintProgress("HybridWarmStart: %s (methods=%d)\n", 
                  config_.enableHybridWarmStart ? "ON" : "OFF", config_.warmStartMethods);
    
    clock_t totalStart = clock();
    int validCount = 0;

    auto BuildMergedStepName = [](const std::vector<int>& indices) -> std::string
    {
        if (indices.empty()) return "merged_empty.txt";
        std::ostringstream oss;
        oss << "merged_";
        for (size_t k = 0; k < indices.size(); ++k)
        {
            if (k) oss << "-";
            oss << indices[k];
        }
        oss << ".txt";
        return oss.str();
    };

    std::vector<int> mergedIndices;
    mergedIndices.reserve(pointClouds_.size());
    
    // ============================================
    // 预处理所有点云（全局统一质心+尺度）
    // ============================================
    if (config_.enablePreprocessing)
    {
        PrintProgress("\n--- Preprocessing point clouds (Global Normalization) ---\n");
        
        // Step 1: 计算所有点云的全局质心
        double globalCx = 0, globalCy = 0, globalCz = 0;
        size_t totalPoints = 0;
        for (int i = 0; i < (int)pointClouds_.size(); ++i)
        {
            for (const auto& p : pointClouds_[i])
            {
                globalCx += p.x;
                globalCy += p.y;
                globalCz += p.z;
            }
            totalPoints += pointClouds_[i].size();
        }
        if (totalPoints > 0)
        {
            globalCx /= (double)totalPoints;
            globalCy /= (double)totalPoints;
            globalCz /= (double)totalPoints;
        }
        
        // Step 2: 计算全局尺度（所有点到全局质心的最大距离）
        float globalMaxDist = 0;
        for (int i = 0; i < (int)pointClouds_.size(); ++i)
        {
            for (const auto& p : pointClouds_[i])
            {
                float dx = p.x - (float)globalCx;
                float dy = p.y - (float)globalCy;
                float dz = p.z - (float)globalCz;
                float dist = std::sqrt(dx*dx + dy*dy + dz*dz);
                if (dist > globalMaxDist) globalMaxDist = dist;
            }
        }
        float globalScale = globalMaxDist / config_.normalizeTargetScale;
        if (globalScale < 1e-6f) globalScale = 1.0f;
        
        PrintProgress("  Global centroid: [%.4f, %.4f, %.4f]\n", globalCx, globalCy, globalCz);
        PrintProgress("  Global scale: %.6f (maxDist=%.4f, targetScale=%.2f)\n", 
                      globalScale, globalMaxDist, config_.normalizeTargetScale);
        
        // Step 3: 用全局质心+尺度归一化所有点云
        globalPreprocessInfo_.centroidData[0] = (float)globalCx;
        globalPreprocessInfo_.centroidData[1] = (float)globalCy;
        globalPreprocessInfo_.centroidData[2] = (float)globalCz;
        globalPreprocessInfo_.jointScale = globalScale;
        globalPreprocessInfo_.applied = true;
        
        for (int i = 0; i < (int)pointClouds_.size(); ++i)
        {
            normalizedClouds_[i].resize(pointClouds_[i].size());
            for (size_t j = 0; j < pointClouds_[i].size(); ++j)
            {
                normalizedClouds_[i][j].x = (pointClouds_[i][j].x - (float)globalCx) / globalScale;
                normalizedClouds_[i][j].y = (pointClouds_[i][j].y - (float)globalCy) / globalScale;
                normalizedClouds_[i][j].z = (pointClouds_[i][j].z - (float)globalCz) / globalScale;
            }
            preprocessInfos_[i] = globalPreprocessInfo_;
            PrintProgress("  View %d: %d points normalized\n", i, (int)normalizedClouds_[i].size());
        }
    }
    else
    {
        // 不预处理，直接使用原始点云
        for (int i = 0; i < (int)pointClouds_.size(); ++i)
        {
            normalizedClouds_[i] = pointClouds_[i];
        }
    }
    
    // 输出点云范围分析信息（用于调试）
    PrintProgress("\n--- Point Cloud Range Analysis ---\n");
    for (int i = 0; i < (int)normalizedClouds_.size(); ++i)
    {
        float extent = ComputePointCloudExtent(normalizedClouds_[i]);
        float adaptiveVoxel = ComputeAdaptiveVoxelSize(normalizedClouds_[i], 0.01f);
        PrintProgress("  View %d: %d points, extent=%.4f, recommendedVoxel=%.6f\n",
                      i, (int)normalizedClouds_[i].size(), extent, adaptiveVoxel);
    }
    
    // 参考视角的变换是单位矩阵
    transforms_[referenceIdx].R = Matrix::eye(3);
    transforms_[referenceIdx].t = Matrix::ones(3, 1) * 0;
    transforms_[referenceIdx].R_original = Matrix::eye(3);
    transforms_[referenceIdx].t_original = Matrix::ones(3, 1) * 0;
    transforms_[referenceIdx].error = 0.0f;
    transforms_[referenceIdx].fitness = 1.0f;
    transforms_[referenceIdx].valid = true;
    transforms_[referenceIdx].timeSeconds = 0.0;
    transforms_[referenceIdx].bestWarmStartMethod = "Reference";
    validCount++;

    mergedIndices.push_back(referenceIdx);
    
    // 初始化累积参考点云（使用归一化后的点云）
    if (config_.useAccumulatedReference)
    {
        accumulatedCloud_ = normalizedClouds_[referenceIdx];
        accumulatedPreprocessInfo_ = preprocessInfos_[referenceIdx];
        
        // 累积参考点云必须下采样，否则 target 会随视角增长而膨胀，DT/能量评估都会越来越慢。
        // 规则：如果配置给了 accumulateVoxelSize>0，作为下限；否则使用自适应体素大小。
        float adaptiveVoxelSize = ComputeAdaptiveVoxelSize(accumulatedCloud_, 0.005f); // 0.5% of extent
        float voxelToUse = (config_.accumulateVoxelSize > 0)
            ? std::max(config_.accumulateVoxelSize, adaptiveVoxelSize)
            : adaptiveVoxelSize;

        PrintProgress("  Accumulate downsample: configured=%.6f, adaptive=%.6f, using=%.6f\n",
                      config_.accumulateVoxelSize, adaptiveVoxelSize, voxelToUse);
        std::vector<POINT3D> downsampled;
        VoxelDownsample(accumulatedCloud_, downsampled, voxelToUse);
        accumulatedCloud_ = std::move(downsampled);
    }
    
    // 依次配准其他视角
    for (int i = 0; i < (int)pointClouds_.size(); ++i)
    {
        if (i == referenceIdx) continue;
        
        PrintProgress("\n--- Registering view %d -> accumulated (0~%d) ---\n", 
                      i, i - 1);
        
        // 选择目标点云（使用归一化后的）
        const std::vector<POINT3D>& target = config_.useAccumulatedReference 
            ? accumulatedCloud_ 
            : normalizedClouds_[referenceIdx];
        
        // 获取预处理信息
        const PreprocessInfo* srcInfo = config_.enablePreprocessing ? &preprocessInfos_[i] : nullptr;
        const PreprocessInfo* tgtInfo = config_.enablePreprocessing ? 
            (config_.useAccumulatedReference ? &accumulatedPreprocessInfo_ : &preprocessInfos_[referenceIdx]) : nullptr;
        
        // 执行成对配准
        ViewTransform tf = PairwiseRegister(normalizedClouds_[i], target, i, srcInfo, tgtInfo);
        
        // ================================================================
        // 借鉴 test.py 的多策略失败恢复机制
        // ================================================================
        float angleDeg = ExtractRotationAngle(tf.R) * 180.0f / 3.1415926536f;
        bool needRetry = (tf.fitness < config_.retryFitnessThreshold) || (angleDeg > config_.accumulateMaxAngle);
        
        if (needRetry)
        {
            PrintProgress("  [WARNING] fitness=%.4f, angle=%.1f° - trying recovery strategies...\n",
                          tf.fitness, angleDeg);
            
            ViewTransform bestTf = tf;
            
            // 策略1（借鉴 test.py）：配准到前一帧而非累积云
            if (config_.enablePrevFrameFallback && i > 1 && config_.useAccumulatedReference)
            {
                PrintProgress("  [Strategy 1] Register to previous frame instead of accumulated...\n");
                
                // 获取前一帧变换后的点云
                const ViewTransform& prevTf = transforms_[i - 1];
                if (prevTf.valid)
                {
                    std::vector<POINT3D> prevTransformed;
                    for (const auto& p : normalizedClouds_[i - 1])
                    {
                        POINT3D tp;
                        tp.x = prevTf.R.val[0][0] * p.x + prevTf.R.val[0][1] * p.y + prevTf.R.val[0][2] * p.z + prevTf.t.val[0][0];
                        tp.y = prevTf.R.val[1][0] * p.x + prevTf.R.val[1][1] * p.y + prevTf.R.val[1][2] * p.z + prevTf.t.val[1][0];
                        tp.z = prevTf.R.val[2][0] * p.x + prevTf.R.val[2][1] * p.y + prevTf.R.val[2][2] * p.z + prevTf.t.val[2][0];
                        prevTransformed.push_back(tp);
                    }
                    
                    ViewTransform tfPrev = PairwiseRegister(normalizedClouds_[i], prevTransformed, i, srcInfo, nullptr);
                    float anglePrev = ExtractRotationAngle(tfPrev.R) * 180.0f / 3.1415926536f;
                    
                    PrintProgress("    -> fitness=%.4f, angle=%.1f°\n", tfPrev.fitness, anglePrev);
                    
                    // 如果角度更合理或 fitness 更高
                    if ((anglePrev < config_.accumulateMaxAngle && tfPrev.fitness > bestTf.fitness * 0.8f) ||
                        (angleDeg > config_.accumulateMaxAngle && anglePrev < config_.accumulateMaxAngle))
                    {
                        if (anglePrev < ExtractRotationAngle(bestTf.R) * 180.0f / 3.1415926536f || 
                            tfPrev.fitness > bestTf.fitness)
                        {
                            bestTf = tfPrev;
                            bestTf.bestWarmStartMethod = "PrevFrame+" + tfPrev.bestWarmStartMethod;
                        }
                    }
                }
            }
            
            // 策略2：尝试备用初始旋转（已有的 TryAlternativeRegistration）
            PrintProgress("  [Strategy 2] Alternative Y-axis rotations...\n");
            ViewTransform tfAlt = TryAlternativeRegistration(normalizedClouds_[i], target, i, srcInfo, tgtInfo);
            float angleAlt = ExtractRotationAngle(tfAlt.R) * 180.0f / 3.1415926536f;
            
            if (tfAlt.valid && tfAlt.fitness > bestTf.fitness && angleAlt < config_.accumulateMaxAngle)
            {
                PrintProgress("    -> fitness=%.4f, angle=%.1f° (improved!)\n", tfAlt.fitness, angleAlt);
                bestTf = tfAlt;
            }
            
            // 使用最佳结果
            tf = bestTf;
            angleDeg = ExtractRotationAngle(tf.R) * 180.0f / 3.1415926536f;
            PrintProgress("  [FINAL] Selected: fitness=%.4f, angle=%.1f°, method=%s\n",
                          tf.fitness, angleDeg, tf.bestWarmStartMethod.c_str());
        }
        
        // 保存结果
        transforms_[i] = tf;
        
        // ================================================================
        // 借鉴 test.py：只有质量足够好才加入累积云，防止错误传播
        // ================================================================
        bool qualityGoodEnough = (tf.fitness >= config_.accumulateMinFitness) && 
                                  (angleDeg < config_.accumulateMaxAngle);
        
        if (tf.valid && qualityGoodEnough)
        {
            validCount++;
            
            // 更新累积点云（使用归一化空间）
            if (config_.useAccumulatedReference)
            {
                UpdateAccumulatedCloud(normalizedClouds_[i], tf.R, tf.t);
                PrintProgress("  [OK] Added to accumulated cloud (%d points)\n", 
                              (int)accumulatedCloud_.size());

                if (config_.saveStepMergedCloud)
                {
                    mergedIndices.push_back(i);
                    const std::string stepName = BuildMergedStepName(mergedIndices);
                    const std::string stepPath = config_.outputDir + "/" + stepName;

                    // 逐步检查用：默认不做离群点过滤，避免“看起来变干净但其实错位”。
                    SaveMergedCloud(stepPath, config_.stepMergedVoxelSize, false);
                }
            }
        }
        else if (tf.valid && !qualityGoodEnough)
        {
            validCount++;  // 仍然算有效（有变换结果）
            PrintProgress("  [SKIP-ACCUM] fitness=%.4f, angle=%.1f° - NOT added to accumulated cloud\n",
                          tf.fitness, angleDeg);
        }
        else if (config_.skipBadRegistration)
        {
            PrintProgress("  [SKIP] Registration failed, skipping this view\n");
        }
    }
    
    double totalTime = (double)(clock() - totalStart) / CLOCKS_PER_SEC;
    
    // ================================================================
    // 后端优化：Pose Graph Optimization
    // ================================================================
    if (config_.enablePoseGraphOptimization && validCount >= 3)
    {
        RunPoseGraphOptimization();
    }
    
    PrintProgress("\n========================================\n");
    PrintProgress("Registration Complete\n");
    PrintProgress("========================================\n");
    PrintProgress("Valid views: %d / %d\n", validCount, (int)pointClouds_.size());
    PrintProgress("Total time: %.2f seconds\n", totalTime);
    
    // 保存结果
    if (config_.saveIntermediateResults)
    {
        std::string tfPath = config_.outputDir + "/transforms.txt";
        SaveTransforms(tfPath);
        
        std::string reportPath = config_.outputDir + "/quality_report.txt";
        SaveQualityReport(reportPath);
    }

    // 调试输出：保存每个 view 变换后的原始点云（不下采样/不滤波）
    if (config_.saveTransformedViewClouds)
    {
        for (int i = 0; i < (int)pointClouds_.size(); ++i)
        {
            if (!transforms_[i].valid) continue;

            char name[256];
            snprintf(name, sizeof(name), "%s/view_%03d_transformed.txt", config_.outputDir.c_str(), i);
            std::ofstream ofs(name);
            if (!ofs.is_open()) continue;

            const Matrix& R = transforms_[i].R_original;
            const Matrix& t = transforms_[i].t_original;

            ofs << pointClouds_[i].size() << "\n";
            for (const auto& p : pointClouds_[i])
            {
                const float x = R.val[0][0] * p.x + R.val[0][1] * p.y + R.val[0][2] * p.z + t.val[0][0];
                const float y = R.val[1][0] * p.x + R.val[1][1] * p.y + R.val[1][2] * p.z + t.val[1][0];
                const float z = R.val[2][0] * p.x + R.val[2][1] * p.y + R.val[2][2] * p.z + t.val[2][0];
                ofs << x << " " << y << " " << z << "\n";
            }
        }
    }
    
    return validCount;
}

ViewTransform MultiviewRobustGoICP::PairwiseRegister(
    const std::vector<POINT3D>& source,
    const std::vector<POINT3D>& target,
    int sourceIdx,
    const PreprocessInfo* srcInfo,
    const PreprocessInfo* tgtInfo)
{
    ViewTransform result;
    result.viewIndex = sourceIdx;
    
    clock_t startTime = clock();
    
    // ============================================
    // 混合热启动：获取最佳初始位姿
    // ============================================
    Matrix initR = Matrix::eye(3);
    Matrix initT = Matrix::ones(3, 1) * 0;
    
    if (config_.enableHybridWarmStart)
    {
        PrintProgress("  Running hybrid warm-start...\n");
        WarmStartResult bestWarmStart = RunHybridWarmStart(source, target);
        if (bestWarmStart.valid)
        {
            initR = bestWarmStart.R;
            initT = bestWarmStart.T;
            result.bestWarmStartMethod = bestWarmStart.methodName;
            PrintProgress("  Best warm-start: %s (error=%.6f)\n", 
                          bestWarmStart.methodName.c_str(), bestWarmStart.error);
        }
    }
    
    // ============================================
    // 创建 RobustGoICP 实例并配置
    // ============================================

    // 快速模式：只跑 warm-start，立即抛出一个结果（用于后续微调/调参）。
    if (!config_.enableBnB)
    {
        result.R = initR;
        result.t = initT;
        result.error = ComputeTotalEnergy(source, target, result.R, result.t);
        result.timeSeconds = (double)(clock() - startTime) / CLOCKS_PER_SEC;

        // ===== Evaluation metrics (RMSE/SSE/Overlap) =====
        // Build a DT on target for evaluation only.
        RobustGoICP eval;
        std::vector<POINT3D> modelPtsEval = target;
        std::vector<POINT3D> dataPtsEval = source;
        eval.pModel = modelPtsEval.data();
        eval.Nm = (int)modelPtsEval.size();
        eval.pData = dataPtsEval.data();
        eval.Nd = (int)dataPtsEval.size();
        eval.dt.SIZE = config_.dtSize;
        eval.dt.expandFactor = config_.dtExpandFactor;
        eval.BuildDT();

        // 使用与 Open3D 一致的自适应 tau：tau = voxel_size * multiplier
        // 在归一化空间中，voxel_size ≈ config_.fitnessVoxelSize
        float adaptiveTau = config_.fitnessVoxelSize * config_.fitnessTauMultiplier;
        
        RobustGoICP::EvalMetrics em = RobustGoICP::EvaluateMetricsDT(
            &eval.dt,
            dataPtsEval.data(),
            (int)dataPtsEval.size(),
            result.R,
            result.t,
            config_.trimFraction,
            (config_.trimFraction > 0),
            1.0f,  // overlapTauRatio = 1.0 (we'll use absolute tau via clamp)
            true,  // clampOverlapTau = true
            adaptiveTau,  // overlapTauMin = adaptiveTau (固定下限)
            adaptiveTau,  // overlapTauMax = adaptiveTau (固定上限)
            eval.useEstimatedTrimForEval);

        if (config_.enablePreprocessing && srcInfo != nullptr && tgtInfo != nullptr)
        {
            ConvertToOriginalCoordinates(result.R, result.t, *srcInfo, *tgtInfo,
                                         result.R_original, result.t_original);
        }
        else
        {
            result.R_original = result.R;
            result.t_original = result.t;
        }

        // fitness 定义：阈值 tau 内匹配成功点比例（与 Open3D 的 registration.fitness 口径一致）
        result.fitness = em.inlierRatio;
        float angleDeg = ExtractRotationAngle(result.R) * 180.0f / 3.1415926536f;
        result.valid = (result.fitness >= config_.minFitnessThreshold) &&
                       (angleDeg <= config_.maxRotationDegrees);

        std::string mode = "WARM";
        if (!result.bestWarmStartMethod.empty())
        {
            mode += ":";
            mode += result.bestWarmStartMethod;
        }
        AppendComparisonSummaryCSV(config_.outputDir, sourceIdx, mode.c_str(), result.error, result.fitness, em);

        PrintProgress("  [FAST] Warm-start-only result: error=%.6f, fitness=%.4f, angle=%.1f deg, time=%.2fs, valid=%d\n",
                      result.error, result.fitness, angleDeg, result.timeSeconds, result.valid);
        return result;
    }

    RobustGoICP goicp;
    
    // 复制点云数据（RobustGoICP需要原始指针）
    std::vector<POINT3D> modelPts = target;
    std::vector<POINT3D> dataPts = source;
    
    goicp.pModel = modelPts.data();
    goicp.Nm = (int)modelPts.size();
    goicp.pData = dataPts.data();
    goicp.Nd = (int)dataPts.size();
    
    // 配置参数
    goicp.MSEThresh = config_.MSEThresh;
    goicp.welschSigma = config_.welschSigma;
    goicp.trimFraction = config_.trimFraction;
    goicp.doTrim = (config_.trimFraction > 0);
    
    // ============================================
    // 根据 objectiveType 设置 robust_useL2
    // ============================================
    // 映射：L2 -> robust_useL2=true, Welsch/TruncatedL2 -> robust_useL2=false
    if (config_.objectiveType == ObjectiveType::L2)
    {
        goicp.robust_useL2 = true;
    }
    else if (config_.objectiveType == ObjectiveType::Welsch)
    {
        goicp.robust_useL2 = false;  // 使用 Welsch 损失
    }
    else // TruncatedL2
    {
        // RobustGoICP 原生不支持 TruncatedL2，这里使用 L2 作为代理
        // 后面会在后处理中使用 TruncatedL2 重新评估并选择最优
        goicp.robust_useL2 = true;
    }
    
    // ============================================
    // 搜索空间配置
    // ============================================
    // 如果有热启动结果，以热启动平移为中心缩小搜索空间
    float transBoxCenter[3] = {0, 0, 0};
    float transBoxHalfWidth = config_.transWidth / 2.0f;
    
    if (config_.enableHybridWarmStart && initR.m > 0 && initT.m > 0)
    {
        // 以热启动平移为中心
        transBoxCenter[0] = initT.val[0][0];
        transBoxCenter[1] = initT.val[1][0];
        transBoxCenter[2] = initT.val[2][0];
        
        // 缩小搜索半径（使用配置参数）
        float extent = std::max(ComputePointCloudExtent(source), ComputePointCloudExtent(target));
        transBoxHalfWidth = extent * config_.warmStartTransBoxRatio;
        if (transBoxHalfWidth < config_.warmStartTransBoxMin)
            transBoxHalfWidth = config_.warmStartTransBoxMin;
        // 可选：不要超过全局盒
        transBoxHalfWidth = std::min(transBoxHalfWidth, config_.transWidth / 2.0f);


        if (transBoxHalfWidth < config_.warmStartTransBoxMin) 
            transBoxHalfWidth = config_.warmStartTransBoxMin;
        
        PrintProgress("  Using warm-start centered translation box: center=(%.3f, %.3f, %.3f), halfWidth=%.3f\n",
                      transBoxCenter[0], transBoxCenter[1], transBoxCenter[2], transBoxHalfWidth);
    }
    
    // 设置搜索空间
    goicp.initNodeRot.a = -config_.rotWidth / 2;
    goicp.initNodeRot.b = -config_.rotWidth / 2;
    goicp.initNodeRot.c = -config_.rotWidth / 2;
    goicp.initNodeRot.w = config_.rotWidth;
    goicp.initNodeRot.l = 0;
    goicp.initNodeRot.lb = 0;
    
    goicp.initNodeTrans.x = transBoxCenter[0] - transBoxHalfWidth;
    goicp.initNodeTrans.y = transBoxCenter[1] - transBoxHalfWidth;
    goicp.initNodeTrans.z = transBoxCenter[2] - transBoxHalfWidth;
    goicp.initNodeTrans.w = transBoxHalfWidth * 2.0f;
    goicp.initNodeTrans.lb = 0;
    
    // 预算控制
    goicp.timeLimitSec = config_.timeLimitSec;
    goicp.maxOuterPops = config_.maxOuterPops;
    goicp.maxInnerPops = config_.maxInnerPops;
    
    // 快速失败检测参数
    goicp.quickFailurePopThreshold = config_.quickFailurePopThreshold;
    goicp.quickFailureLBThreshold = config_.quickFailureLBThreshold;
    goicp.quickFailureGapMultiplier = config_.quickFailureGapMultiplier;
    
    // DT配置
    goicp.dt.SIZE = config_.dtSize;
    goicp.dt.expandFactor = config_.dtExpandFactor;
    
    // 输出目录
    char outDir[512];
    snprintf(outDir, sizeof(outDir), "%s/view_%03d", 
             config_.outputDir.c_str(), sourceIdx);
    if(config_.saveIntermediateResults)
    {
        MKDIR(outDir);
        goicp.outputDir = outDir;
    }
    else
    {
        // Disable RobustGoICP artifact I/O (checkpoint/current_points/progress logs)
        // to avoid massive Windows text dumping overhead.
        goicp.outputDir.clear();
    }
    
    goicp.debug = config_.verbose;

    // RobustGoICP 的写盘输出（checkpoint_*.txt/current_points/progress_stats.csv 等）很耗时。
    // 用 multiview 的 saveIntermediateResults 统一控制。
    goicp.saveIntermediateResults = config_.saveIntermediateResults;
    goicp.saveFinalTransform = config_.saveIntermediateResults;
    if(!config_.saveIntermediateResults)
        goicp.progressInterval = 0;

    // 自适应触发：warm-start 足够好时跳过 BnB（进一步提速）
    goicp.enableAdaptiveBnBTrigger = config_.enableAdaptiveBnBTrigger;
    goicp.bnbTriggerFitnessThresh = config_.bnbTriggerFitnessThresh;
    goicp.bnbTriggerRmseThresh = config_.bnbTriggerRmseThresh;
    
    // 构建距离变换
    goicp.BuildDT();

    // ============================================
    // 先评估 warm-start（DT 指标，可比）：若质量足够好则直接跳过 BnB
    // 目标：先用 warm-start 快速给出稳定结果，只有在 fitness 不达标时才用 BnB 修正。
    // ============================================
    const bool hasWarm = (config_.enableHybridWarmStart && initR.m > 0 && initT.m > 0);
    RobustGoICP::EvalMetrics emWarm;
    bool skipBnBByWarmQuality = false;

    if (config_.enableAdaptiveBnBTrigger && hasWarm &&
        config_.bnbTriggerFitnessThresh > 0.0f && config_.bnbTriggerRmseThresh > 0.0f)
    {
        emWarm = RobustGoICP::EvaluateMetricsDT(
            &goicp.dt,
            dataPts.data(),
            (int)dataPts.size(),
            initR,
            initT,
            config_.trimFraction,
            (config_.trimFraction > 0),
            goicp.overlapTauRatio,
            goicp.clampOverlapTau,
            goicp.overlapTauMin,
            goicp.overlapTauMax,
            goicp.useEstimatedTrimForEval);

        // 注意：这里的 inlierRMSE 是在 tau(bboxDiag*ratio) 内的 RMSE。
        // bnbTriggerRmseThresh 作为“接受阈值”使用（单位：预处理后的尺度）。
        if (emWarm.inlierRatio >= config_.bnbTriggerFitnessThresh &&
            emWarm.inlierRMSE <= config_.bnbTriggerRmseThresh)
        {
            skipBnBByWarmQuality = true;
            PrintProgress("  [Adaptive] Warm-start OK -> skip BnB (fitness=%.4f, inlier_rmse=%.6f, tau=%.6f)\n",
                          emWarm.inlierRatio, emWarm.inlierRMSE, emWarm.tau);
        }
        else
        {
            PrintProgress("  [Adaptive] Warm-start NOT enough -> run BnB (fitness=%.4f, inlier_rmse=%.6f, tau=%.6f)\n",
                          emWarm.inlierRatio, emWarm.inlierRMSE, emWarm.tau);
        }
    }

    // 使用 multiview warm-start 作为 RobustGoICP 的外部初始化，并关闭 RobustGoICP 内部 warm-start
    // 这样可以避免重复跑 DirectICP/FPFH+RANSAC 等耗时步骤。
    if (config_.enableHybridWarmStart && initR.m > 0 && initT.m > 0)
    {
        goicp.useExternalInit = true;
        goicp.externalInitR = initR;
        goicp.externalInitT = initT;
        goicp.enableInternalWarmStart = false;
    }

    // warm-start 足够好：直接返回（不跑 BnB）
    if (skipBnBByWarmQuality)
    {
        result.R = initR;
        result.t = initT;
        result.error = ComputeTotalEnergy(source, target, result.R, result.t);
        result.timeSeconds = (double)(clock() - startTime) / CLOCKS_PER_SEC;

        if (config_.enablePreprocessing && srcInfo != nullptr && tgtInfo != nullptr)
        {
            ConvertToOriginalCoordinates(result.R, result.t, *srcInfo, *tgtInfo,
                                         result.R_original, result.t_original);
        }
        else
        {
            result.R_original = result.R;
            result.t_original = result.t;
        }

        // fitness 定义：inlierRatio
        result.fitness = emWarm.inlierRatio;
        float angleDeg = ExtractRotationAngle(result.R) * 180.0f / 3.1415926536f;
        result.valid = (result.fitness >= config_.minFitnessThreshold) &&
                       (angleDeg <= config_.maxRotationDegrees);

        std::string mode = "WARM";
        if (!result.bestWarmStartMethod.empty())
        {
            mode += ":";
            mode += result.bestWarmStartMethod;
        }
        AppendComparisonSummaryCSV(config_.outputDir, sourceIdx, mode.c_str(), result.error, result.fitness, emWarm);

        PrintProgress("  [SKIP BNB] Using warm-start: error=%.6f, fitness=%.4f, angle=%.1f deg, time=%.2fs, valid=%d\n",
                      result.error, result.fitness, angleDeg, result.timeSeconds, result.valid);
        return result;
    }
    
    // 执行配准
    PrintProgress("  Running RobustGoICP...\n");
    float error = goicp.Register();
    
    // 获取结果（归一化空间下）
    result.R = goicp.optR;
    result.t = goicp.optT;
    result.error = error;
    
    // ============================================
    // 比较 BnB 结果与热启动结果：使用 DT 指标（可比），而不是能量（不同损失/目标函数可能不可比）
    // 优先选择更高的 inlierRatio，其次选择更小的 inlierRMSE。
    // ============================================
    RobustGoICP::EvalMetrics emBnB = RobustGoICP::EvaluateMetricsDT(
        &goicp.dt,
        dataPts.data(),
        (int)dataPts.size(),
        result.R,
        result.t,
        config_.trimFraction,
        (config_.trimFraction > 0),
        goicp.overlapTauRatio,
        goicp.clampOverlapTau,
        goicp.overlapTauMin,
        goicp.overlapTauMax,
        goicp.useEstimatedTrimForEval);

    if (hasWarm)
    {
        if (emWarm.N == 0)
        {
            emWarm = RobustGoICP::EvaluateMetricsDT(
                &goicp.dt,
                dataPts.data(),
                (int)dataPts.size(),
                initR,
                initT,
                config_.trimFraction,
                (config_.trimFraction > 0),
                goicp.overlapTauRatio,
                goicp.clampOverlapTau,
                goicp.overlapTauMin,
                goicp.overlapTauMax,
                goicp.useEstimatedTrimForEval);
        }

        PrintProgress("  Comparing (DT metrics): BnB fitness=%.4f rmse=%.6f | Warm fitness=%.4f rmse=%.6f\n",
                      emBnB.inlierRatio, emBnB.inlierRMSE,
                      emWarm.inlierRatio, emWarm.inlierRMSE);

        bool warmBetter = false;
        if (emWarm.inlierRatio > emBnB.inlierRatio + 1e-6f)
            warmBetter = true;
        else if (std::fabs(emWarm.inlierRatio - emBnB.inlierRatio) <= 1e-6f)
            warmBetter = (emWarm.inlierRMSE < emBnB.inlierRMSE);

        if (warmBetter)
        {
            result.R = initR;
            result.t = initT;
            emBnB = emWarm;
            PrintProgress("  -> Using warm-start result (better DT metrics)\n");
        }
        else
        {
            PrintProgress("  -> Using BnB result (better DT metrics)\n");
        }
    }

    // 统一目标函数能量用于输出/记录（注意：不同 objectiveType 的能量不可横向比较）
    result.error = ComputeTotalEnergy(source, target, result.R, result.t);
    
    // TruncatedL2 已经在 ComputeTotalEnergy 中处理（根据 objectiveType）
    
    result.timeSeconds = (double)(clock() - startTime) / CLOCKS_PER_SEC;
    
    // ============================================
    // 逆变换：转换回原始坐标系
    // ============================================
    if (config_.enablePreprocessing && srcInfo != nullptr && tgtInfo != nullptr)
    {
        ConvertToOriginalCoordinates(result.R, result.t, *srcInfo, *tgtInfo,
                                     result.R_original, result.t_original);
        PrintProgress("  Converted to original coordinates\n");
    }
    else
    {
        result.R_original = result.R;
        result.t_original = result.t;
    }
    
    // ===== Evaluation metrics (RMSE/SSE/Overlap) =====
    // Reuse the DT built inside goicp for a consistent evaluation.
    // 如果上面做过 warm-vs-bnb 选择，这里直接复用对应 pose 的 metrics。
    RobustGoICP::EvalMetrics em = emBnB;

    // fitness 定义：阈值 tau 内匹配成功点比例（与 Open3D 的 registration.fitness 口径一致）
    result.fitness = em.inlierRatio;

    // 检查有效性
    float angleDeg = ExtractRotationAngle(result.R) * 180.0f / 3.1415926536f;
    result.valid = (result.fitness >= config_.minFitnessThreshold) &&
                   (angleDeg <= config_.maxRotationDegrees);

    PrintProgress("  Result: error=%.6f, fitness=%.4f, angle=%.1f deg, time=%.2fs, valid=%d\n",
                  result.error, result.fitness, angleDeg, result.timeSeconds, result.valid);

    {
        std::string mode;
        if (config_.enableHybridWarmStart && !result.bestWarmStartMethod.empty())
        {
            mode = "BNB+WARM:";
            mode += result.bestWarmStartMethod;
        }
        else
        {
            mode = "BNB";
        }
        AppendComparisonSummaryCSV(config_.outputDir, sourceIdx, mode.c_str(), result.error, result.fitness, em);
    }
    
    return result;
}

bool MultiviewRobustGoICP::IsTransformValid(const ViewTransform& tf) const
{
    if (tf.fitness < config_.minFitnessThreshold)
        return false;
    
    float angleDeg = ExtractRotationAngle(tf.R) * 180.0f / 3.1415926536f;
    if (angleDeg > config_.maxRotationDegrees)
        return false;
    
    // 检查旋转矩阵正交性
    Matrix R_copy = tf.R;  // 创建非const副本用于转置运算
    Matrix RtR = (~R_copy) * R_copy;
    float orthoError = 0.0f;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            orthoError += std::abs(RtR.val[i][j] - (i == j ? 1.0f : 0.0f));
    
    if (orthoError > 0.1f)
        return false;
    
    return true;
}

ViewTransform MultiviewRobustGoICP::TryAlternativeRegistration(
    const std::vector<POINT3D>& source,
    const std::vector<POINT3D>& target,
    int sourceIdx,
    const PreprocessInfo* srcInfo,
    const PreprocessInfo* tgtInfo)
{
    ViewTransform best;
    best.fitness = 0.0f;
    best.valid = false;

    // 为了让备用策略的 fitness 与主流程一致，这里对 target 构建一次 DT，用于快速统计 inlierRatio。
    RobustGoICP eval;
    std::vector<POINT3D> modelPtsEval = target;
    eval.pModel = modelPtsEval.data();
    eval.Nm = (int)modelPtsEval.size();
    eval.dt.SIZE = config_.dtSize;
    eval.dt.expandFactor = config_.dtExpandFactor;
    eval.BuildDT();

    // 备用策略只做“轻量 warm-start + 评估”，不重复跑 BnB。
    // 目标：尽快给出一个更靠谱的初始结果（先抛出一个可用结果）。
    const float angles[] = {0, 0.5235987756f, 1.0471975512f, 1.5707963268f, -0.5235987756f, -1.0471975512f};

    for (float angle : angles)
    {
        float c = std::cos(angle);
        float s = std::sin(angle);

        Matrix preR = Matrix::eye(3);
        preR.val[0][0] = c;  preR.val[0][2] = s;
        preR.val[2][0] = -s; preR.val[2][2] = c;

        std::vector<POINT3D> rotatedSource = source;
        for (auto& p : rotatedSource)
        {
            float x = p.x * c + p.z * s;
            float z = -p.x * s + p.z * c;
            p.x = x;
            p.z = z;
        }

        WarmStartResult ws;
        if (config_.enableHybridWarmStart)
        {
            ws = RunHybridWarmStart(rotatedSource, target);
        }
        else
        {
            ws = RunDirectICP(rotatedSource, target);
            ws.methodName = "DirectICP";
            ws.error = ComputeTotalEnergy(rotatedSource, target, ws.R, ws.T);
            ws.valid = true;
        }

        if (!ws.valid)
            continue;

        // 合成到原 source 空间：q = R_ws * (preR * p) + t_ws => R = R_ws*preR, t=t_ws
        Matrix R_combined = ws.R * preR;
        Matrix t_combined = ws.T;

        float energy = ComputeTotalEnergy(source, target, R_combined, t_combined);
        RobustGoICP::EvalMetrics em = RobustGoICP::EvaluateMetricsDT(
            &eval.dt,
            source.data(),
            (int)source.size(),
            R_combined,
            t_combined,
            config_.trimFraction,
            (config_.trimFraction > 0),
            eval.overlapTauRatio,
            eval.clampOverlapTau,
            eval.overlapTauMin,
            eval.overlapTauMax,
            eval.useEstimatedTrimForEval);

        float fitness = em.inlierRatio;
        float angleDeg = ExtractRotationAngle(R_combined) * 180.0f / 3.1415926536f;
        bool valid = (fitness >= config_.minFitnessThreshold) && (angleDeg <= config_.maxRotationDegrees);

        if (valid && fitness > best.fitness)
        {
            best.viewIndex = sourceIdx;
            best.R = R_combined;
            best.t = t_combined;
            best.error = energy;
            best.fitness = fitness;
            best.valid = true;
            best.bestWarmStartMethod = "AltY(" + std::to_string((int)(angleDeg + 0.5f)) + ")+" + ws.methodName;
            best.timeSeconds = ws.timeSeconds;

            if (config_.enablePreprocessing && srcInfo && tgtInfo)
            {
                ConvertToOriginalCoordinates(best.R, best.t, *srcInfo, *tgtInfo,
                                             best.R_original, best.t_original);
            }
            else
            {
                best.R_original = best.R;
                best.t_original = best.t;
            }
        }
    }
    
    return best;
}

// ============================================================
// 后端优化：Pose Graph Optimization (简化版 Gauss-Newton)
// ============================================================
void MultiviewRobustGoICP::RunPoseGraphOptimization()
{
    if (!config_.enablePoseGraphOptimization)
        return;
    
    int n = (int)transforms_.size();
    if (n < 3)
    {
        PrintProgress("  [PGO] Skipped: need at least 3 views\n");
        return;
    }
    
    PrintProgress("\n========================================\n");
    PrintProgress("Pose Graph Optimization (Backend)\n");
    PrintProgress("========================================\n");
    
    // 简化版：基于相邻帧的相对位姿误差进行迭代优化
    // 使用 point-to-point ICP 思想的迭代细化
    
    for (int iter = 0; iter < config_.pgoMaxIterations; ++iter)
    {
        float totalError = 0.0f;
        int validPairs = 0;
        
        // 计算相邻帧的配准误差并微调
        for (int i = 1; i < n; ++i)
        {
            if (!transforms_[i].valid || !transforms_[i-1].valid)
                continue;
            
            // 将 view i 的点变换到全局坐标系
            std::vector<POINT3D> ptsI_global;
            for (const auto& p : normalizedClouds_[i])
            {
                POINT3D tp;
                tp.x = transforms_[i].R.val[0][0] * p.x + transforms_[i].R.val[0][1] * p.y + 
                       transforms_[i].R.val[0][2] * p.z + transforms_[i].t.val[0][0];
                tp.y = transforms_[i].R.val[1][0] * p.x + transforms_[i].R.val[1][1] * p.y + 
                       transforms_[i].R.val[1][2] * p.z + transforms_[i].t.val[1][0];
                tp.z = transforms_[i].R.val[2][0] * p.x + transforms_[i].R.val[2][1] * p.y + 
                       transforms_[i].R.val[2][2] * p.z + transforms_[i].t.val[2][0];
                ptsI_global.push_back(tp);
            }
            
            // 将 view i-1 的点变换到全局坐标系
            std::vector<POINT3D> ptsJ_global;
            for (const auto& p : normalizedClouds_[i-1])
            {
                POINT3D tp;
                tp.x = transforms_[i-1].R.val[0][0] * p.x + transforms_[i-1].R.val[0][1] * p.y + 
                       transforms_[i-1].R.val[0][2] * p.z + transforms_[i-1].t.val[0][0];
                tp.y = transforms_[i-1].R.val[1][0] * p.x + transforms_[i-1].R.val[1][1] * p.y + 
                       transforms_[i-1].R.val[1][2] * p.z + transforms_[i-1].t.val[1][0];
                tp.z = transforms_[i-1].R.val[2][0] * p.x + transforms_[i-1].R.val[2][1] * p.y + 
                       transforms_[i-1].R.val[2][2] * p.z + transforms_[i-1].t.val[2][0];
                ptsJ_global.push_back(tp);
            }
            
            // 使用 ICP 细化 view i 到 view i-1 的变换
            WarmStartResult refine = RunDirectICP(ptsI_global, ptsJ_global);
            
            if (refine.valid)
            {
                // 检查细化量是否很小（收敛检测）
                float dt = std::sqrt(refine.T.val[0][0] * refine.T.val[0][0] +
                                    refine.T.val[1][0] * refine.T.val[1][0] +
                                    refine.T.val[2][0] * refine.T.val[2][0]);
                
                // 应用小幅修正到 view i 的变换
                if (dt < 0.1f)  // 只接受小幅调整
                {
                    // 新变换 = refine * 原变换
                    Matrix newR = refine.R * transforms_[i].R;
                    Matrix newT = refine.R * transforms_[i].t + refine.T;
                    
                    transforms_[i].R = newR;
                    transforms_[i].t = newT;
                    
                    totalError += dt;
                    validPairs++;
                }
            }
        }
        
        float avgError = (validPairs > 0) ? (totalError / validPairs) : 0.0f;
        
        if (iter == 0 || (iter + 1) % 10 == 0)
        {
            PrintProgress("  [PGO] Iter %d: avg_delta=%.6f\n", iter + 1, avgError);
        }
        
        // 收敛检测
        if (avgError < config_.pgoConvergenceThreshold)
        {
            PrintProgress("  [PGO] Converged at iter %d (delta=%.6f < %.6f)\n",
                          iter + 1, avgError, config_.pgoConvergenceThreshold);
            break;
        }
    }
    
    // 更新原始坐标系变换
    for (int i = 0; i < n; ++i)
    {
        if (transforms_[i].valid && config_.enablePreprocessing)
        {
            ConvertToOriginalCoordinates(transforms_[i].R, transforms_[i].t,
                                         preprocessInfos_[i], preprocessInfos_[0],
                                         transforms_[i].R_original, transforms_[i].t_original);
        }
    }
    
    PrintProgress("  [PGO] Done.\n");
}

// ============================================================
// 多种子方向性 BnB
// ============================================================
ViewTransform MultiviewRobustGoICP::RunMultiSeedBnB(
    const std::vector<POINT3D>& source,
    const std::vector<POINT3D>& target,
    int sourceIdx,
    const Matrix& initR,
    const Matrix& initT)
{
    ViewTransform best;
    best.fitness = 0.0f;
    best.error = 1e30f;
    best.valid = false;
    
    // 定义多个旋转种子（绕Y轴）：0°, ±45°, ±90°
    const float seedAngles[] = {0.0f, 0.7854f, -0.7854f, 1.5708f, -1.5708f};  // 弧度
    const int numSeeds = 5;
    
    PrintProgress("  [MultiSeedBnB] Testing %d rotation seeds...\n", numSeeds);
    
    for (int s = 0; s < numSeeds; ++s)
    {
        float seedAngle = seedAngles[s];
        float c = std::cos(seedAngle);
        float ss = std::sin(seedAngle);
        
        // 构建种子旋转矩阵（绕Y轴）
        Matrix seedR = Matrix::eye(3);
        seedR.val[0][0] = c;  seedR.val[0][2] = ss;
        seedR.val[2][0] = -ss; seedR.val[2][2] = c;
        
        // 组合初始旋转
        Matrix combinedInitR = seedR * initR;
        
        // 为这个种子创建 RobustGoICP 实例
        RobustGoICP goicp;
        
        // 设置点云
        std::vector<POINT3D> modelPts = target;
        std::vector<POINT3D> dataPts = source;
        
        goicp.pModel = modelPts.data();
        goicp.Nm = (int)modelPts.size();
        goicp.pData = dataPts.data();
        goicp.Nd = (int)dataPts.size();
        
        // 设置约束搜索空间（以种子为中心的小范围）
        goicp.initNodeRot.a = -config_.multiSeedRotWidth;
        goicp.initNodeRot.b = -config_.multiSeedRotWidth;
        goicp.initNodeRot.c = -config_.multiSeedRotWidth;
        goicp.initNodeRot.w = config_.multiSeedRotWidth;  // 约 ±30° 范围
        
        goicp.initNodeTrans.x = initT.val[0][0] - 0.5f;
        goicp.initNodeTrans.y = initT.val[1][0] - 0.5f;
        goicp.initNodeTrans.z = initT.val[2][0] - 0.5f;
        goicp.initNodeTrans.w = 1.0f;
        
        // 配置
        goicp.MSEThresh = config_.MSEThresh;
        goicp.welschSigma = config_.welschSigma;
        goicp.robust_useL2 = config_.robust_useL2 ? 1 : 0;
        goicp.trimFraction = config_.trimFraction;
        goicp.timeLimitSec = config_.timeLimitSec / numSeeds;  // 分配时间
        goicp.maxOuterPops = config_.maxOuterPops / numSeeds;
        goicp.maxInnerPops = config_.maxInnerPops;
        
        goicp.dt.SIZE = config_.dtSize;
        goicp.dt.expandFactor = config_.dtExpandFactor;
        
        goicp.saveIntermediateResults = false;
        goicp.saveFinalTransform = false;
        
        // 构建 DT
        goicp.BuildDT();
        
        // 运行约束 BnB
        goicp.Register();
        
        // 组合结果：最终旋转 = BnB结果 * 种子旋转
        Matrix finalR = goicp.optR * seedR;
        Matrix finalT = goicp.optT;
        
        // 评估
        float tau = config_.fitnessVoxelSize * config_.fitnessTauMultiplier;
        RobustGoICP::EvalMetrics em = RobustGoICP::EvaluateMetricsDT(
            &goicp.dt, source.data(), (int)source.size(),
            finalR, finalT,
            config_.trimFraction, (config_.trimFraction > 0),
            tau / 1.0f,  // 直接使用绝对 tau
            false, 0.0f, 1.0f, false);
        
        float fitness = em.inlierRatio;
        
        PrintProgress("    Seed %d (%.0f°): energy=%.4f, fitness=%.4f\n",
                      s, seedAngle * 180.0f / 3.1416f, goicp.optError, fitness);
        
        // 选择最优
        if (fitness > best.fitness || (fitness == best.fitness && goicp.optError < best.error))
        {
            best.viewIndex = sourceIdx;
            best.R = finalR;
            best.t = finalT;
            best.error = goicp.optError;
            best.fitness = fitness;
            best.valid = true;
            best.bestWarmStartMethod = "MultiSeedBnB(" + std::to_string((int)(seedAngle * 180.0f / 3.1416f)) + ")";
        }
    }
    
    PrintProgress("  [MultiSeedBnB] Best: fitness=%.4f, error=%.4f\n", best.fitness, best.error);
    
    return best;
}

void MultiviewRobustGoICP::UpdateAccumulatedCloud(
    const std::vector<POINT3D>& newPoints,
    const Matrix& R, const Matrix& t)
{
    // 变换新点云
    for (const auto& p : newPoints)
    {
        POINT3D tp;
        tp.x = R.val[0][0] * p.x + R.val[0][1] * p.y + R.val[0][2] * p.z + t.val[0][0];
        tp.y = R.val[1][0] * p.x + R.val[1][1] * p.y + R.val[1][2] * p.z + t.val[1][0];
        tp.z = R.val[2][0] * p.x + R.val[2][1] * p.y + R.val[2][2] * p.z + t.val[2][0];
        accumulatedCloud_.push_back(tp);
    }
    
    // 使用自适应体素大小下采样防止过大
    float adaptiveVoxelSize = ComputeAdaptiveVoxelSize(accumulatedCloud_, 0.005f);
    float voxelToUse = (config_.accumulateVoxelSize > 0)
        ? std::max(config_.accumulateVoxelSize, adaptiveVoxelSize)
        : adaptiveVoxelSize;
    std::vector<POINT3D> downsampled;
    VoxelDownsample(accumulatedCloud_, downsampled, voxelToUse);
    accumulatedCloud_ = std::move(downsampled);
}

// ============================================================
// 结果获取
// ============================================================

const ViewTransform& MultiviewRobustGoICP::GetTransform(int viewIdx) const
{
    static ViewTransform dummy;
    if (viewIdx < 0 || viewIdx >= (int)transforms_.size())
        return dummy;
    return transforms_[viewIdx];
}

const std::vector<ViewTransform>& MultiviewRobustGoICP::GetAllTransforms() const
{
    return transforms_;
}

RegistrationMetrics MultiviewRobustGoICP::EvaluateQuality() const
{
    RegistrationMetrics m;
    m.totalViews = (int)transforms_.size();
    
    float sumError = 0, sumFitness = 0;
    
    for (const auto& tf : transforms_)
    {
        if (tf.valid)
        {
            m.validViews++;
            sumError += tf.error;
            sumFitness += tf.fitness;
            m.totalTime += tf.timeSeconds;
        }
    }
    
    if (m.validViews > 0)
    {
        m.avgError = sumError / m.validViews;
        m.avgFitness = sumFitness / m.validViews;
    }
    
    // 质量评分 (0~100)
    float validRatio = (float)m.validViews / m.totalViews;
    m.qualityScore = validRatio * 50.0f + m.avgFitness * 50.0f;
    
    return m;
}

void MultiviewRobustGoICP::GetMergedCloud(
    std::vector<POINT3D>& mergedPoints,
    float voxelSize,
    bool removeOutliers) const
{
    mergedPoints.clear();
    
    // 合并所有有效视角（使用原始坐标系下的变换）
    for (int i = 0; i < (int)pointClouds_.size(); ++i)
    {
        if (!transforms_[i].valid) continue;
        
        // 使用原始坐标系变换（如果启用了预处理）
        const Matrix& R = transforms_[i].R_original;
        const Matrix& t = transforms_[i].t_original;
        
        // 使用原始点云（未归一化）
        for (const auto& p : pointClouds_[i])
        {
            POINT3D tp;
            tp.x = R.val[0][0] * p.x + R.val[0][1] * p.y + R.val[0][2] * p.z + t.val[0][0];
            tp.y = R.val[1][0] * p.x + R.val[1][1] * p.y + R.val[1][2] * p.z + t.val[1][0];
            tp.z = R.val[2][0] * p.x + R.val[2][1] * p.y + R.val[2][2] * p.z + t.val[2][0];
            mergedPoints.push_back(tp);
        }
    }
    
    // 下采样
    if (voxelSize > 0)
    {
        std::vector<POINT3D> downsampled;
        VoxelDownsample(mergedPoints, downsampled, voxelSize);
        mergedPoints = std::move(downsampled);
    }
    
    // 去除离群点
    if (removeOutliers)
    {
        std::vector<POINT3D> filtered;
        int k = config_.finalOutlierNbNeighbors;
        if (k < 5) k = 5;
        float stdRatio = config_.finalOutlierStdRatio;
        if (!(stdRatio > 0.0f)) stdRatio = 2.0f;
        RemoveStatisticalOutliers(mergedPoints, filtered, k, stdRatio);
        mergedPoints = std::move(filtered);
    }
}

// ============================================================
// 文件保存
// ============================================================

bool MultiviewRobustGoICP::SaveMergedCloud(
    const std::string& filepath,
    float voxelSize,
    bool removeOutliers) const
{
    std::vector<POINT3D> merged;
    GetMergedCloud(merged, voxelSize, removeOutliers);
    
    std::ofstream ofs(filepath);
    if (!ofs.is_open()) return false;
    
    ofs << merged.size() << "\n";
    for (const auto& p : merged)
    {
        ofs << p.x << " " << p.y << " " << p.z << "\n";
    }
    
    PrintProgress("Saved merged cloud: %d points to %s\n", 
                  (int)merged.size(), filepath.c_str());
    return true;
}

bool MultiviewRobustGoICP::SaveTransforms(const std::string& filepath) const
{
    std::ofstream ofs(filepath);
    if (!ofs.is_open()) return false;
    
    ofs << "# Multi-view Registration Transforms\n";
    ofs << "# Generated by MultiviewRobustGoICP\n";
    ofs << "# Note: R_original/t_original are in original coordinate system\n\n";
    
    for (const auto& tf : transforms_)
    {
        ofs << "=== View " << tf.viewIndex << " ===\n";
        ofs << "Valid: " << (tf.valid ? "Yes" : "No") << "\n";
        ofs << "Error: " << tf.error << "\n";
        ofs << "Fitness: " << tf.fitness << "\n";
        ofs << "Time: " << tf.timeSeconds << "s\n";
        ofs << "WarmStartMethod: " << tf.bestWarmStartMethod << "\n";
        
        ofs << "\n[Normalized Space]\n";
        ofs << "Rotation:\n";
        for (int i = 0; i < 3; ++i)
        {
            ofs << "  " << tf.R.val[i][0] << " " << tf.R.val[i][1] << " " << tf.R.val[i][2] << "\n";
        }
        ofs << "Translation: " << tf.t.val[0][0] << " " << tf.t.val[1][0] << " " << tf.t.val[2][0] << "\n";
        
        ofs << "\n[Original Coordinates]\n";
        ofs << "Rotation:\n";
        for (int i = 0; i < 3; ++i)
        {
            ofs << "  " << tf.R_original.val[i][0] << " " << tf.R_original.val[i][1] << " " << tf.R_original.val[i][2] << "\n";
        }
        ofs << "Translation: " << tf.t_original.val[0][0] << " " << tf.t_original.val[1][0] << " " << tf.t_original.val[2][0] << "\n\n";
    }
    
    return true;
}

bool MultiviewRobustGoICP::SaveQualityReport(const std::string& filepath) const
{
    std::ofstream ofs(filepath);
    if (!ofs.is_open()) return false;
    
    RegistrationMetrics m = EvaluateQuality();
    
    ofs << "========================================\n";
    ofs << "Multi-view Registration Quality Report\n";
    ofs << "========================================\n\n";
    
    ofs << "--- Summary ---\n";
    ofs << "Total views: " << m.totalViews << "\n";
    ofs << "Valid views: " << m.validViews << "\n";
    ofs << "Average error: " << m.avgError << "\n";
    ofs << "Average fitness: " << m.avgFitness << "\n";
    ofs << "Total time: " << m.totalTime << "s\n";
    ofs << "Quality score: " << m.qualityScore << "/100\n\n";
    
    ofs << "--- Per-view Details ---\n";
    for (const auto& tf : transforms_)
    {
        float angleDeg = ExtractRotationAngle(tf.R) * 180.0f / 3.1415926536f;
        ofs << "View " << tf.viewIndex << ": ";
        ofs << (tf.valid ? "[OK]" : "[FAIL]");
        ofs << " error=" << tf.error;
        ofs << " fitness=" << tf.fitness;
        ofs << " angle=" << angleDeg << "deg";
        ofs << " time=" << tf.timeSeconds << "s";
        if (!tf.bestWarmStartMethod.empty())
            ofs << " warmStart=" << tf.bestWarmStartMethod;
        ofs << "\n";
    }
    
    return true;
}

// ============================================================
// 工具函数
// ============================================================

void MultiviewRobustGoICP::VoxelDownsample(
    const std::vector<POINT3D>& input,
    std::vector<POINT3D>& output,
    float voxelSize)
{
    if (voxelSize <= 0 || input.empty())
    {
        output = input;
        return;
    }
    
    // 使用哈希表进行体素下采样
    struct VoxelKey
    {
        int x, y, z;
        bool operator==(const VoxelKey& o) const { return x == o.x && y == o.y && z == o.z; }
    };
    
    struct VoxelKeyHash
    {
        size_t operator()(const VoxelKey& k) const
        {
            return ((size_t)k.x * 73856093) ^ ((size_t)k.y * 19349663) ^ ((size_t)k.z * 83492791);
        }
    };
    
    std::unordered_map<VoxelKey, std::pair<POINT3D, int>, VoxelKeyHash> voxels;
    
    float invVoxel = 1.0f / voxelSize;
    for (const auto& p : input)
    {
        VoxelKey key;
        key.x = (int)std::floor(p.x * invVoxel);
        key.y = (int)std::floor(p.y * invVoxel);
        key.z = (int)std::floor(p.z * invVoxel);
        
        auto& v = voxels[key];
        v.first.x += p.x;
        v.first.y += p.y;
        v.first.z += p.z;
        v.second++;
    }
    
    output.clear();
    output.reserve(voxels.size());
    
    for (auto& kv : voxels)
    {
        POINT3D avg;
        avg.x = kv.second.first.x / kv.second.second;
        avg.y = kv.second.first.y / kv.second.second;
        avg.z = kv.second.first.z / kv.second.second;
        output.push_back(avg);
    }
}

void MultiviewRobustGoICP::RemoveStatisticalOutliers(
    const std::vector<POINT3D>& input,
    std::vector<POINT3D>& output,
    int nbNeighbors,
    float stdRatio)
{
    if (input.size() < (size_t)nbNeighbors)
    {
        output = input;
        return;
    }
    
    // 简化实现：计算每个点到其他点的平均距离
    std::vector<float> meanDists(input.size(), 0.0f);
    
    // 为了效率，只采样一部分点计算
    int sampleStep = std::max(1, (int)input.size() / 1000);
    
    for (size_t i = 0; i < input.size(); ++i)
    {
        std::vector<float> dists;
        dists.reserve(nbNeighbors);
        
        for (size_t j = 0; j < input.size() && dists.size() < (size_t)(nbNeighbors * 2); j += sampleStep)
        {
            if (i == j) continue;
            float dx = input[i].x - input[j].x;
            float dy = input[i].y - input[j].y;
            float dz = input[i].z - input[j].z;
            dists.push_back(std::sqrt(dx*dx + dy*dy + dz*dz));
        }
        
        if (dists.size() > (size_t)nbNeighbors)
        {
            std::nth_element(dists.begin(), dists.begin() + nbNeighbors, dists.end());
            dists.resize(nbNeighbors);
        }
        
        float sum = 0;
        for (float d : dists) sum += d;
        meanDists[i] = dists.empty() ? 0 : sum / dists.size();
    }
    
    // 计算均值和标准差
    float globalMean = 0, globalStd = 0;
    for (float d : meanDists) globalMean += d;
    globalMean /= meanDists.size();
    
    for (float d : meanDists) globalStd += (d - globalMean) * (d - globalMean);
    globalStd = std::sqrt(globalStd / meanDists.size());
    
    // 过滤
    float threshold = globalMean + stdRatio * globalStd;
    output.clear();
    output.reserve(input.size());
    
    for (size_t i = 0; i < input.size(); ++i)
    {
        if (meanDists[i] <= threshold)
            output.push_back(input[i]);
    }
}

void MultiviewRobustGoICP::ComputeBoundingBox(
    const std::vector<POINT3D>& points,
    float& minX, float& minY, float& minZ,
    float& maxX, float& maxY, float& maxZ)
{
    minX = minY = minZ = 1e30f;
    maxX = maxY = maxZ = -1e30f;
    
    for (const auto& p : points)
    {
        if (p.x < minX) minX = p.x;
        if (p.y < minY) minY = p.y;
        if (p.z < minZ) minZ = p.z;
        if (p.x > maxX) maxX = p.x;
        if (p.y > maxY) maxY = p.y;
        if (p.z > maxZ) maxZ = p.z;
    }
}

void MultiviewRobustGoICP::NormalizePointCloud(
    std::vector<POINT3D>& points,
    float& centroidX, float& centroidY, float& centroidZ,
    float& scale)
{
    // 计算质心
    centroidX = centroidY = centroidZ = 0;
    for (const auto& p : points)
    {
        centroidX += p.x;
        centroidY += p.y;
        centroidZ += p.z;
    }
    centroidX /= points.size();
    centroidY /= points.size();
    centroidZ /= points.size();
    
    // 中心化并计算尺度
    scale = 0;
    for (auto& p : points)
    {
        p.x -= centroidX;
        p.y -= centroidY;
        p.z -= centroidZ;
        float dist = std::sqrt(p.x*p.x + p.y*p.y + p.z*p.z);
        if (dist > scale) scale = dist;
    }
    
    // 归一化
    if (scale > 0)
    {
        for (auto& p : points)
        {
            p.x /= scale;
            p.y /= scale;
            p.z /= scale;
        }
    }
}

void MultiviewRobustGoICP::DenormalizePointCloud(
    std::vector<POINT3D>& points,
    float centroidX, float centroidY, float centroidZ,
    float scale)
{
    for (auto& p : points)
    {
        p.x = p.x * scale + centroidX;
        p.y = p.y * scale + centroidY;
        p.z = p.z * scale + centroidZ;
    }
}

float MultiviewRobustGoICP::ExtractRotationAngle(const Matrix& R)
{
    // 从旋转矩阵提取旋转角度
    float trace = R.val[0][0] + R.val[1][1] + R.val[2][2];
    float cosAngle = (trace - 1.0f) / 2.0f;
    
    // 数值稳定性
    if (cosAngle > 1.0f) cosAngle = 1.0f;
    if (cosAngle < -1.0f) cosAngle = -1.0f;
    
    return std::acos(cosAngle);
}

void MultiviewRobustGoICP::PrintProgress(const char* fmt, ...) const
{
    if (!config_.verbose) return;
    
    va_list args;
    va_start(args, fmt);
    vprintf(fmt, args);
    va_end(args);
    fflush(stdout);
}

// ============================================================
// 预处理与逆变换
// ============================================================

void MultiviewRobustGoICP::PreprocessPointCloud(std::vector<POINT3D>& points, PreprocessInfo& info)
{
    if (points.empty())
    {
        info.applied = false;
        return;
    }
    
    // 计算质心
    float cx = 0, cy = 0, cz = 0;
    for (const auto& p : points)
    {
        cx += p.x;
        cy += p.y;
        cz += p.z;
    }
    cx /= points.size();
    cy /= points.size();
    cz /= points.size();
    
    info.centroidData[0] = cx;
    info.centroidData[1] = cy;
    info.centroidData[2] = cz;
    
    // 中心化
    for (auto& p : points)
    {
        p.x -= cx;
        p.y -= cy;
        p.z -= cz;
    }
    
    // 计算最大距离（尺度）
    float maxDist = 0;
    for (const auto& p : points)
    {
        float d = std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
        if (d > maxDist) maxDist = d;
    }
    
    // 归一化到目标尺度，添加边界裕量防止点被切掉
    // 使用 config_.preprocessScaleMargin（默认 1.1，即 10% 裕量）
    float scaleMargin = config_.preprocessScaleMargin;
    if (scaleMargin < 1.0f) scaleMargin = 1.0f;  // 至少不缩小
    
    float scale = (maxDist * scaleMargin) / config_.normalizeTargetScale;
    if (scale < 1e-6f) scale = 1.0f;
    info.jointScale = scale;
    
    for (auto& p : points)
    {
        p.x /= scale;
        p.y /= scale;
        p.z /= scale;
    }
    
    info.applied = true;
}

void MultiviewRobustGoICP::ConvertToOriginalCoordinates(
    const Matrix& R_norm, const Matrix& t_norm,
    const PreprocessInfo& srcInfo, const PreprocessInfo& tgtInfo,
    Matrix& R_orig, Matrix& t_orig)
{
    // 全局统一预处理下（所有 view 使用相同的质心 c 和尺度 s）：
    //   p_norm = (p_orig - c) / s
    //   p_aligned_norm = R_norm * p_norm + t_norm
    //   p_aligned_orig = p_aligned_norm * s + c
    //                  = R_norm * (p_orig - c) + t_norm * s + c
    //                  = R_norm * p_orig - R_norm * c + t_norm * s + c
    //                  = R_norm * p_orig + (t_norm * s + c - R_norm * c)
    //
    // 因此：
    //   R_orig = R_norm
    //   t_orig = s * t_norm + c - R_norm * c
    //         = s * t_norm + (I - R_norm) * c
    //
    // 注意：当 srcInfo == tgtInfo（全局统一预处理）时，上述公式成立。
    // 如果 srcInfo != tgtInfo，则回退到旧的通用公式。
    
    R_orig = R_norm;  // 旋转矩阵不变
    
    float s = srcInfo.jointScale;  // 全局统一尺度
    float cx = srcInfo.centroidData[0];
    float cy = srcInfo.centroidData[1];
    float cz = srcInfo.centroidData[2];
    
    // 检查是否全局统一预处理（srcInfo == tgtInfo）
    bool unified = (std::fabs(srcInfo.jointScale - tgtInfo.jointScale) < 1e-6f) &&
                   (std::fabs(srcInfo.centroidData[0] - tgtInfo.centroidData[0]) < 1e-6f) &&
                   (std::fabs(srcInfo.centroidData[1] - tgtInfo.centroidData[1]) < 1e-6f) &&
                   (std::fabs(srcInfo.centroidData[2] - tgtInfo.centroidData[2]) < 1e-6f);
    
    if (unified)
    {
        // 简化公式：t_orig = s * t_norm + (I - R) * c
        // (I - R) * c = c - R * c
        float Rc_x = R_norm.val[0][0] * cx + R_norm.val[0][1] * cy + R_norm.val[0][2] * cz;
        float Rc_y = R_norm.val[1][0] * cx + R_norm.val[1][1] * cy + R_norm.val[1][2] * cz;
        float Rc_z = R_norm.val[2][0] * cx + R_norm.val[2][1] * cy + R_norm.val[2][2] * cz;
        
        t_orig = Matrix::ones(3, 1) * 0;
        t_orig.val[0][0] = s * t_norm.val[0][0] + cx - Rc_x;
        t_orig.val[1][0] = s * t_norm.val[1][0] + cy - Rc_y;
        t_orig.val[2][0] = s * t_norm.val[2][0] + cz - Rc_z;
    }
    else
    {
        // 旧的通用公式（src 和 tgt 有不同预处理参数）
        float s_src = srcInfo.jointScale;
        float s_tgt = tgtInfo.jointScale;
        float cx_src = srcInfo.centroidData[0];
        float cy_src = srcInfo.centroidData[1];
        float cz_src = srcInfo.centroidData[2];
        float cx_tgt = tgtInfo.centroidData[0];
        float cy_tgt = tgtInfo.centroidData[1];
        float cz_tgt = tgtInfo.centroidData[2];
        
        float Rc_x = R_norm.val[0][0] * cx_src + R_norm.val[0][1] * cy_src + R_norm.val[0][2] * cz_src;
        float Rc_y = R_norm.val[1][0] * cx_src + R_norm.val[1][1] * cy_src + R_norm.val[1][2] * cz_src;
        float Rc_z = R_norm.val[2][0] * cx_src + R_norm.val[2][1] * cy_src + R_norm.val[2][2] * cz_src;
        
        float scaleRatio = s_tgt / s_src;
        
        t_orig = Matrix::ones(3, 1) * 0;
        t_orig.val[0][0] = s_tgt * t_norm.val[0][0] + cx_tgt - scaleRatio * Rc_x;
        t_orig.val[1][0] = s_tgt * t_norm.val[1][0] + cy_tgt - scaleRatio * Rc_y;
        t_orig.val[2][0] = s_tgt * t_norm.val[2][0] + cz_tgt - scaleRatio * Rc_z;
    }
}

// ============================================================
// 目标函数计算
// ============================================================

float MultiviewRobustGoICP::ComputePointLoss(float dist2) const
{
    switch (config_.objectiveType)
    {
        case ObjectiveType::L2:
            // L2 SSE: d²
            return dist2;
            
        case ObjectiveType::Welsch:
        {
            // Welsch: 1 - e^(-d²/2σ²)
            float sigma2 = config_.welschSigma * config_.welschSigma;
            return 1.0f - std::exp(-dist2 / (2.0f * sigma2));
        }
        
        case ObjectiveType::TruncatedL2:
        {
            // Truncated L2: min(d²/β², c̄²)
            float beta2 = config_.truncatedL2_beta * config_.truncatedL2_beta;
            float cbar2 = config_.truncatedL2_cbar * config_.truncatedL2_cbar;
            float normalized = dist2 / beta2;
            return std::min(normalized, cbar2);
        }
        
        default:
            return dist2;
    }
}

float MultiviewRobustGoICP::ComputeTotalEnergy(
    const std::vector<POINT3D>& source,
    const std::vector<POINT3D>& target,
    const Matrix& R, const Matrix& t) const
{
    if (source.empty() || target.empty()) return 1e30f;
    
    // ============================================
    // 使用 nanoflann KD-Tree 加速最近邻查询
    // 复杂度从 O(N*M) 降低到 O(N*log(M))
    // ============================================
    
    // 构建 target 点云的 KD-Tree（使用全局定义的适配器）
    PointCloud3D_Adapter targetCloud;
    targetCloud.x.reserve(target.size());
    targetCloud.y.reserve(target.size());
    targetCloud.z.reserve(target.size());
    
    for (const auto& pt : target)
    {
        targetCloud.x.push_back(pt.x);
        targetCloud.y.push_back(pt.y);
        targetCloud.z.push_back(pt.z);
    }
    
    KDTree3D_Multiview kdtree(3, targetCloud, nanoflann::KDTreeSingleIndexAdaptorParams(10));
    kdtree.buildIndex();
    
    // 计算总能量
    float totalEnergy = 0;
    
    for (const auto& ps : source)
    {
        // 变换source点
        float tx = R.val[0][0] * ps.x + R.val[0][1] * ps.y + R.val[0][2] * ps.z + t.val[0][0];
        float ty = R.val[1][0] * ps.x + R.val[1][1] * ps.y + R.val[1][2] * ps.z + t.val[1][0];
        float tz = R.val[2][0] * ps.x + R.val[2][1] * ps.y + R.val[2][2] * ps.z + t.val[2][0];
        
        // KD-Tree 最近邻查询
        float query[3] = {tx, ty, tz};
        size_t retIndex = 0;
        float outDistSqr = 0;
        nanoflann::KNNResultSet<float> resultSet(1);
        resultSet.init(&retIndex, &outDistSqr);
        kdtree.findNeighbors(resultSet, query, nanoflann::SearchParams(10));
        
        totalEnergy += ComputePointLoss(outDistSqr);
    }
    
    return totalEnergy;
}

// ============================================================
// 混合热启动方法
// ============================================================

WarmStartResult MultiviewRobustGoICP::RunHybridWarmStart(
    const std::vector<POINT3D>& source,
    const std::vector<POINT3D>& target)
{
    lastWarmStartResults_.clear();
    
    auto runAndRecord = [&](const std::string& name, 
                            WarmStartResult (MultiviewRobustGoICP::*method)(
                                const std::vector<POINT3D>&, const std::vector<POINT3D>&))
    {
        WarmStartResult result = (this->*method)(source, target);
        result.methodName = name;
        
        // 使用统一的能量计算
        result.error = ComputeTotalEnergy(source, target, result.R, result.T);
        
        lastWarmStartResults_.push_back(result);
        
        PrintProgress("    %s: error=%.6f, time=%.3fs\n", 
                      name.c_str(), result.error, result.timeSeconds);
    };
    
    // 根据位掩码执行启用的方法
    if (config_.warmStartMethods & 1)  // FPFH + RANSAC + ICP
        runAndRecord("FPFH+RANSAC+ICP", &MultiviewRobustGoICP::RunFPFH_RANSAC_ICP);
    
    if (config_.warmStartMethods & 2)  // Direct ICP
        runAndRecord("DirectICP", &MultiviewRobustGoICP::RunDirectICP);
    
    if (config_.warmStartMethods & 4)  // NDT + ICP
        runAndRecord("NDT+ICP", &MultiviewRobustGoICP::RunNDT_ICP);
    
    if (config_.warmStartMethods & 8)  // GICP
        runAndRecord("GICP", &MultiviewRobustGoICP::RunGICP);
    
    // ================================================================
    // Multi-Angle Retry 策略（借鉴 test.py）
    // 当所有方法的最佳结果仍不够好时，尝试多个初始旋转角度
    // ================================================================
    WarmStartResult currentBest;
    currentBest.error = 1e30f;
    for (const auto& r : lastWarmStartResults_)
    {
        if (r.error < currentBest.error)
            currentBest = r;
    }
    
    // 计算当前最佳的 fitness（用于判断是否需要 multi-angle retry）
    float currentFitness = 0.0f;
#ifdef HAVE_PCL
    {
        using PointT = pcl::PointXYZ;
        using CloudT = pcl::PointCloud<PointT>;
        auto srcCloud = CloudT::Ptr(new CloudT);
        auto tgtCloud = CloudT::Ptr(new CloudT);
        srcCloud->reserve(source.size());
        tgtCloud->reserve(target.size());
        for(const auto& p : source) srcCloud->push_back(PointT(p.x, p.y, p.z));
        for(const auto& p : target) tgtCloud->push_back(PointT(p.x, p.y, p.z));

        float vSrc = ComputeAdaptiveVoxelSizePCL(srcCloud, 0.01f);
        float vTgt = ComputeAdaptiveVoxelSizePCL(tgtCloud, 0.01f);
        float adaptiveVoxel = std::min(vSrc, vTgt);
        float distThresh = adaptiveVoxel * 2.5f;

        auto srcDown = CloudT::Ptr(new CloudT);
        auto tgtDown = CloudT::Ptr(new CloudT);
        pcl::VoxelGrid<PointT> vg;
        vg.setLeafSize(adaptiveVoxel, adaptiveVoxel, adaptiveVoxel);
        vg.setInputCloud(srcCloud);
        vg.filter(*srcDown);
        vg.setInputCloud(tgtCloud);
        vg.filter(*tgtDown);

        Eigen::Matrix4f T0 = ToEigen4f(currentBest.R, currentBest.T);
        KdInlierEval em = EvaluateInliersKD_PCL(srcDown, tgtDown, T0, distThresh);
        currentFitness = em.inlierRatio;
    }
#else
    if (currentBest.error < 1e29f)
    {
        // Fallback heuristic when PCL not available
        currentFitness = std::exp(-currentBest.error / (float)std::max<size_t>(1, source.size()));
    }
#endif

    // 如果 fitness 较低（< 0.5），尝试 multi-angle
    if (currentFitness < 0.5f)
    {
        PrintProgress("    [Multi-Angle Retry] Current best not good enough, trying rotations...\n");
        
        // 测试多个 Y 轴旋转角度：0°, ±30°, ±45°, ±60°, ±90°
        const float testAngles[] = {0.0f, 0.5236f, -0.5236f, 0.7854f, -0.7854f, 
                                    1.0472f, -1.0472f, 1.5708f, -1.5708f};
        const int numAngles = 9;
        
        for (int a = 0; a < numAngles; ++a)
        {
            float angle = testAngles[a];
            float c = std::cos(angle);
            float s = std::sin(angle);
            
            // 构建 Y 轴旋转矩阵
            Matrix preR = Matrix::eye(3);
            preR.val[0][0] = c;  preR.val[0][2] = s;
            preR.val[2][0] = -s; preR.val[2][2] = c;
            
            // 预旋转 source 点云
            std::vector<POINT3D> rotatedSource;
            rotatedSource.reserve(source.size());
            for (const auto& p : source)
            {
                POINT3D rp;
                rp.x = c * p.x + s * p.z;
                rp.y = p.y;
                rp.z = -s * p.x + c * p.z;
                rotatedSource.push_back(rp);
            }
            
            // 用 DirectICP 快速测试
            WarmStartResult testResult = RunDirectICP(rotatedSource, target);
            
            // 组合变换：final = ICP_result * preR
            Matrix combinedR = testResult.R * preR;
            
            // 计算组合后的能量
            float combinedEnergy = ComputeTotalEnergy(source, target, combinedR, testResult.T);
            
            if (combinedEnergy < currentBest.error)
            {
                currentBest.R = combinedR;
                currentBest.T = testResult.T;
                currentBest.error = combinedEnergy;
                currentBest.valid = true;
                currentBest.methodName = "MultiAngle(" + std::to_string((int)(angle * 180.0f / 3.1416f)) + ")+ICP";
                currentBest.timeSeconds = testResult.timeSeconds;
                
                PrintProgress("      Angle %.0f°: energy=%.4f (improved!)\n", 
                              angle * 180.0f / 3.1416f, combinedEnergy);
            }
        }
        
        // 将最佳 multi-angle 结果加入候选
        if (currentBest.methodName.find("MultiAngle") != std::string::npos)
        {
            lastWarmStartResults_.push_back(currentBest);
        }
    }
    
    // 选择最优
    WarmStartResult best;
    best.error = 1e30f;
    
    for (const auto& r : lastWarmStartResults_)
    {
        if (r.error < best.error)
        {
            best = r;
        }
    }
    
    if (best.error < 1e29f)
    {
        best.valid = true;
    }

#ifdef HAVE_PCL
    // ================================================================
    // 关键增强：对最终 best warm-start 做一次统一“抛光”
    // 目标：提升首次两两配准精度，让后续 BnB/累积配准更稳定。
    // 流程：多轮 P2P ICP（从松到紧）-> 若 inlierRatio 足够高，再做 P2Plane。
    // ================================================================
    if(best.valid)
    {
        using PointT = pcl::PointXYZ;
        using CloudT = pcl::PointCloud<PointT>;

        auto srcCloud = CloudT::Ptr(new CloudT);
        auto tgtCloud = CloudT::Ptr(new CloudT);
        srcCloud->reserve(source.size());
        tgtCloud->reserve(target.size());
        for(const auto& p : source) srcCloud->push_back(PointT(p.x, p.y, p.z));
        for(const auto& p : target) tgtCloud->push_back(PointT(p.x, p.y, p.z));

        float vSrc = ComputeAdaptiveVoxelSizePCL(srcCloud, 0.01f);
        float vTgt = ComputeAdaptiveVoxelSizePCL(tgtCloud, 0.01f);
        float adaptiveVoxel = std::min(vSrc, vTgt);

        auto srcDown = CloudT::Ptr(new CloudT);
        auto tgtDown = CloudT::Ptr(new CloudT);
        pcl::VoxelGrid<PointT> vg;
        vg.setLeafSize(adaptiveVoxel, adaptiveVoxel, adaptiveVoxel);
        vg.setInputCloud(srcCloud);
        vg.filter(*srcDown);
        vg.setInputCloud(tgtCloud);
        vg.filter(*tgtDown);

        const float distThresh = adaptiveVoxel * 2.5f;
        const float strictThresh = distThresh * 0.25f;
        const float gate = 0.5f; // match test.py spirit: only do P2Plane when fitness is decent

        Eigen::Matrix4f T0 = ToEigen4f(best.R, best.T);
        KdInlierEval pre = EvaluateInliersKD_PCL(srcDown, tgtDown, T0, strictThresh);

        Eigen::Matrix4f T1 = PolishWithPointToPlaneIfGood(
            srcDown, tgtDown, T0,
            distThresh, strictThresh,
            gate);

        KdInlierEval post = EvaluateInliersKD_PCL(srcDown, tgtDown, T1, strictThresh);

        // Accept polish if it doesn't reduce inlier ratio.
        if(post.inlierRatio + 1e-6f >= pre.inlierRatio)
        {
            FromEigen4f(T1, best.R, best.T);
            best.error = ComputeTotalEnergy(source, target, best.R, best.T);
            PrintProgress("    [WarmStart Polish] strictTau=%.6f fitness: %.4f -> %.4f | rmse: %.6f -> %.6f\n",
                          strictThresh,
                          pre.inlierRatio, post.inlierRatio,
                          pre.inlierRMSE, post.inlierRMSE);
        }
        else
        {
            PrintProgress("    [WarmStart Polish] rejected (fitness %.4f -> %.4f)\n", pre.inlierRatio, post.inlierRatio);
        }
    }
#endif
    
    return best;
}

WarmStartResult MultiviewRobustGoICP::RunFPFH_RANSAC_ICP(
    const std::vector<POINT3D>& source,
    const std::vector<POINT3D>& target)
{
    WarmStartResult result;
    result.R = Matrix::eye(3);
    result.T = Matrix::ones(3, 1) * 0;
    
    clock_t t0 = clock();
    
#ifdef HAVE_PCL
    // PCL实现（如果可用）
    using PointT = pcl::PointXYZ;
    using CloudT = pcl::PointCloud<PointT>;
    
    auto srcCloud = CloudT::Ptr(new CloudT);
    auto tgtCloud = CloudT::Ptr(new CloudT);
    
    for (const auto& p : source) srcCloud->push_back(PointT(p.x, p.y, p.z));
    for (const auto& p : target) tgtCloud->push_back(PointT(p.x, p.y, p.z));
    
    // 使用自适应体素大小进行下采样
    float vSrc = ComputeAdaptiveVoxelSizePCL(srcCloud, 0.01f);
    float vTgt = ComputeAdaptiveVoxelSizePCL(tgtCloud, 0.01f);
    float adaptiveVoxel = std::min(vSrc, vTgt);
    PrintProgress("      FPFH voxel size: %.6f (adaptive)\n", adaptiveVoxel);
    
    auto srcDown = CloudT::Ptr(new CloudT);
    auto tgtDown = CloudT::Ptr(new CloudT);
    pcl::VoxelGrid<PointT> vg;
    vg.setLeafSize(adaptiveVoxel, adaptiveVoxel, adaptiveVoxel);
    vg.setInputCloud(srcCloud);
    vg.filter(*srcDown);
    vg.setInputCloud(tgtCloud);
    vg.filter(*tgtDown);
    
    PrintProgress("      After downsample: src=%d, tgt=%d\n", 
                  (int)srcDown->size(), (int)tgtDown->size());
    
    // 计算法向量（使用自适应搜索半径）
    float normalRadius = adaptiveVoxel * 2.5f;
    auto srcNormals = pcl::PointCloud<pcl::Normal>::Ptr(new pcl::PointCloud<pcl::Normal>);
    auto tgtNormals = pcl::PointCloud<pcl::Normal>::Ptr(new pcl::PointCloud<pcl::Normal>);
    pcl::NormalEstimation<PointT, pcl::Normal> ne;
    auto tree = pcl::search::KdTree<PointT>::Ptr(new pcl::search::KdTree<PointT>);
    ne.setSearchMethod(tree);
    ne.setRadiusSearch(normalRadius);
    ne.setInputCloud(srcDown);
    ne.compute(*srcNormals);
    ne.setInputCloud(tgtDown);
    ne.compute(*tgtNormals);
    
    // 计算FPFH特征（使用自适应搜索半径）
    float fpfhRadius = adaptiveVoxel * 5.0f;
    using FPFH = pcl::FPFHSignature33;
    auto srcFPFH = pcl::PointCloud<FPFH>::Ptr(new pcl::PointCloud<FPFH>);
    auto tgtFPFH = pcl::PointCloud<FPFH>::Ptr(new pcl::PointCloud<FPFH>);
    pcl::FPFHEstimation<PointT, pcl::Normal, FPFH> fpfh;
    fpfh.setSearchMethod(tree);
    fpfh.setRadiusSearch(fpfhRadius);
    fpfh.setInputCloud(srcDown);
    fpfh.setInputNormals(srcNormals);
    fpfh.compute(*srcFPFH);
    fpfh.setInputCloud(tgtDown);
    fpfh.setInputNormals(tgtNormals);
    fpfh.compute(*tgtFPFH);
    
    // RANSAC配准（使用自适应参数）
    float sacMinDist = adaptiveVoxel * 2.5f;
    float sacMaxCorr = adaptiveVoxel * 5.0f;
    pcl::SampleConsensusInitialAlignment<PointT, PointT, FPFH> sac_ia;
    sac_ia.setInputSource(srcDown);
    sac_ia.setSourceFeatures(srcFPFH);
    sac_ia.setInputTarget(tgtDown);
    sac_ia.setTargetFeatures(tgtFPFH);
    sac_ia.setMinSampleDistance(sacMinDist);
    sac_ia.setMaxCorrespondenceDistance(sacMaxCorr);
    sac_ia.setMaximumIterations(500);
    
    CloudT aligned;
    sac_ia.align(aligned);
    
    Eigen::Matrix4f T = sac_ia.getFinalTransformation();
    
    // ICP精配准（使用自适应参数）
    float icpMaxCorr = adaptiveVoxel * 2.5f;
    pcl::IterativeClosestPoint<PointT, PointT> icp;
    icp.setInputSource(srcCloud);
    icp.setInputTarget(tgtCloud);
    icp.setMaximumIterations(50);
    icp.setMaxCorrespondenceDistance(icpMaxCorr);
    
    CloudT finalAligned;
    icp.align(finalAligned, T);
    
    if (icp.hasConverged())
        T = icp.getFinalTransformation();
    
    // ================================================================
    // Point-to-Plane ICP 最终抛光（借鉴 test.py）
    // 只有在前面 ICP 收敛且质量较好时才执行
    // ================================================================
    if (icp.hasConverged() && icp.getFitnessScore() < icpMaxCorr)
    {
        // 创建带法向量的点云
        using PointNT = pcl::PointNormal;
        auto srcWithNormals = pcl::PointCloud<PointNT>::Ptr(new pcl::PointCloud<PointNT>);
        auto tgtWithNormals = pcl::PointCloud<PointNT>::Ptr(new pcl::PointCloud<PointNT>);
        
        pcl::concatenateFields(*srcDown, *srcNormals, *srcWithNormals);
        pcl::concatenateFields(*tgtDown, *tgtNormals, *tgtWithNormals);
        
        // Point-to-Plane ICP with very tight threshold
        pcl::IterativeClosestPointWithNormals<PointNT, PointNT> icpP2Plane;
        icpP2Plane.setInputSource(srcWithNormals);
        icpP2Plane.setInputTarget(tgtWithNormals);
        icpP2Plane.setMaximumIterations(30);
        icpP2Plane.setMaxCorrespondenceDistance(icpMaxCorr * 0.5f);  // 更紧的阈值
        icpP2Plane.setTransformationEpsilon(1e-8);
        
        pcl::PointCloud<PointNT> finalP2Plane;
        icpP2Plane.align(finalP2Plane, T);
        
        if (icpP2Plane.hasConverged())
        {
            T = icpP2Plane.getFinalTransformation();
            PrintProgress("      Point-to-Plane refinement: fitness=%.6f\n", icpP2Plane.getFitnessScore());
        }
    }
    
    // 提取结果
    result.R.val[0][0] = T(0,0); result.R.val[0][1] = T(0,1); result.R.val[0][2] = T(0,2);
    result.R.val[1][0] = T(1,0); result.R.val[1][1] = T(1,1); result.R.val[1][2] = T(1,2);
    result.R.val[2][0] = T(2,0); result.R.val[2][1] = T(2,1); result.R.val[2][2] = T(2,2);
    result.T.val[0][0] = T(0,3);
    result.T.val[1][0] = T(1,3);
    result.T.val[2][0] = T(2,3);
    result.valid = true;
#else
    // 无PCL：使用简单的多分辨率ICP
    result = RunDirectICP(source, target);
#endif
    
    result.timeSeconds = (double)(clock() - t0) / CLOCKS_PER_SEC;
    return result;
}

WarmStartResult MultiviewRobustGoICP::RunDirectICP(
    const std::vector<POINT3D>& source,
    const std::vector<POINT3D>& target)
{
    WarmStartResult result;
    result.R = Matrix::eye(3);
    result.T = Matrix::ones(3, 1) * 0;
    
    clock_t t0 = clock();
    
#ifdef HAVE_PCL
    using PointT = pcl::PointXYZ;
    using CloudT = pcl::PointCloud<PointT>;
    
    auto srcCloud = CloudT::Ptr(new CloudT);
    auto tgtCloud = CloudT::Ptr(new CloudT);
    
    for (const auto& p : source) srcCloud->push_back(PointT(p.x, p.y, p.z));
    for (const auto& p : target) tgtCloud->push_back(PointT(p.x, p.y, p.z));
    
    float vSrc = ComputeAdaptiveVoxelSizePCL(srcCloud, 0.01f);
    float vTgt = ComputeAdaptiveVoxelSizePCL(tgtCloud, 0.01f);
    float adaptiveVoxel = std::min(vSrc, vTgt);

    // Downsample for stable ICP + normal estimation
    auto srcDown = CloudT::Ptr(new CloudT);
    auto tgtDown = CloudT::Ptr(new CloudT);
    {
        pcl::VoxelGrid<PointT> vg;
        vg.setLeafSize(adaptiveVoxel, adaptiveVoxel, adaptiveVoxel);
        vg.setInputCloud(srcCloud);
        vg.filter(*srcDown);
        vg.setInputCloud(tgtCloud);
        vg.filter(*tgtDown);
    }

    // Match test.py: distance_threshold = voxel_size * 2.5
    const float distThresh = adaptiveVoxel * 2.5f;
    const float strictThresh = distThresh * 0.25f;
    const float gate = 0.5f;

    Eigen::Matrix4f T = Eigen::Matrix4f::Identity();
    // Multi-stage point-to-point ICP + conditional point-to-plane polish
    T = PolishWithPointToPlaneIfGood(srcDown, tgtDown, T, distThresh, strictThresh, gate);

    // Accept as valid if we get reasonable overlap under strict threshold.
    KdInlierEval em = EvaluateInliersKD_PCL(srcDown, tgtDown, T, strictThresh);
    if(em.inlierRatio > 0.0f)
    {
        result.valid = true;
        FromEigen4f(T, result.R, result.T);
    }
#else
    // 简单ICP实现（无PCL依赖）
    // 这里提供一个基础的点到点ICP
    Matrix R = Matrix::eye(3);
    Matrix t = Matrix::ones(3, 1) * 0;
    
    const int maxIter = 50;
    const float convergenceThresh = 1e-6f;
    
    for (int iter = 0; iter < maxIter; ++iter)
    {
        // 对应点查找 + SVD求解（简化版）
        // 实际应用中需要更完整的实现
        // 这里只返回单位变换
        break;
    }
    
    result.R = R;
    result.T = t;
    result.valid = true;
#endif
    
    result.timeSeconds = (double)(clock() - t0) / CLOCKS_PER_SEC;
    return result;
}

WarmStartResult MultiviewRobustGoICP::RunNDT_ICP(
    const std::vector<POINT3D>& source,
    const std::vector<POINT3D>& target)
{
    WarmStartResult result;
    result.R = Matrix::eye(3);
    result.T = Matrix::ones(3, 1) * 0;
    
    clock_t t0 = clock();
    
#ifdef HAVE_PCL
    using PointT = pcl::PointXYZ;
    using CloudT = pcl::PointCloud<PointT>;
    
    auto srcCloud = CloudT::Ptr(new CloudT);
    auto tgtCloud = CloudT::Ptr(new CloudT);
    
    for (const auto& p : source) srcCloud->push_back(PointT(p.x, p.y, p.z));
    for (const auto& p : target) tgtCloud->push_back(PointT(p.x, p.y, p.z));
    
    // 使用自适应体素大小进行下采样
    float adaptiveVoxel = ComputeAdaptiveVoxelSizePCL(srcCloud, 0.01f);
    
    auto srcDown = CloudT::Ptr(new CloudT);
    auto tgtDown = CloudT::Ptr(new CloudT);
    pcl::VoxelGrid<PointT> vg;
    vg.setLeafSize(adaptiveVoxel, adaptiveVoxel, adaptiveVoxel);
    vg.setInputCloud(srcCloud);
    vg.filter(*srcDown);
    vg.setInputCloud(tgtCloud);
    vg.filter(*tgtDown);
    
    Eigen::Matrix4f T = Eigen::Matrix4f::Identity();
    
    // ============================================
    // 真正的 NDT 粗配准（使用自适应参数）
    // ============================================
    {
        pcl::NormalDistributionsTransform<PointT, PointT> ndt;
        
        // NDT 参数配置（使用自适应分辨率）
        float ndtResolution = adaptiveVoxel * 25.0f;  // NDT网格分辨率
        ndt.setTransformationEpsilon(0.01);   // 收敛阈值
        ndt.setStepSize(adaptiveVoxel * 5.0f); // 牛顿步长
        ndt.setResolution(ndtResolution);     // NDT 网格分辨率 (重要参数)
        ndt.setMaximumIterations(35);         // 最大迭代次数
        
        ndt.setInputSource(srcDown);
        ndt.setInputTarget(tgtDown);
        
        CloudT aligned;
        ndt.align(aligned);
        
        if (ndt.hasConverged())
        {
            T = ndt.getFinalTransformation();
            PrintProgress("    NDT converged with score: %.6f\n", ndt.getFitnessScore());
        }
        else
        {
            PrintProgress("    NDT did not converge, using identity\n");
        }
    }
    
    // ICP 精配准（使用自适应参数）
    float icpMaxCorr = adaptiveVoxel * 2.5f;
    {
        pcl::IterativeClosestPoint<PointT, PointT> icp;
        icp.setInputSource(srcCloud);
        icp.setInputTarget(tgtCloud);
        icp.setMaximumIterations(50);
        icp.setMaxCorrespondenceDistance(icpMaxCorr);
        icp.setTransformationEpsilon(1e-9);
        icp.setEuclideanFitnessEpsilon(1e-8);
        
        CloudT aligned;
        icp.align(aligned, T);
        if (icp.hasConverged()) 
        {
            T = icp.getFinalTransformation();
        }
    }
    
    // ============================================
    // Point-to-Plane ICP 最终抛光（提升配准精度）
    // ============================================
    {
        using PointNT = pcl::PointNormal;
        
        // 计算法线
        auto srcNormals = pcl::PointCloud<pcl::Normal>::Ptr(new pcl::PointCloud<pcl::Normal>);
        auto tgtNormals = pcl::PointCloud<pcl::Normal>::Ptr(new pcl::PointCloud<pcl::Normal>);
        
        pcl::NormalEstimation<PointT, pcl::Normal> ne;
        pcl::search::KdTree<PointT>::Ptr tree(new pcl::search::KdTree<PointT>());
        ne.setSearchMethod(tree);
        ne.setRadiusSearch(adaptiveVoxel * 3.0f);  // 法线估计半径
        
        ne.setInputCloud(srcDown);
        ne.compute(*srcNormals);
        ne.setInputCloud(tgtDown);
        ne.compute(*tgtNormals);
        
        // 合并点云和法线
        auto srcWithNormals = pcl::PointCloud<PointNT>::Ptr(new pcl::PointCloud<PointNT>);
        auto tgtWithNormals = pcl::PointCloud<PointNT>::Ptr(new pcl::PointCloud<PointNT>);
        
        pcl::concatenateFields(*srcDown, *srcNormals, *srcWithNormals);
        pcl::concatenateFields(*tgtDown, *tgtNormals, *tgtWithNormals);
        
        // Point-to-Plane ICP
        pcl::IterativeClosestPointWithNormals<PointNT, PointNT> icpP2Plane;
        icpP2Plane.setInputSource(srcWithNormals);
        icpP2Plane.setInputTarget(tgtWithNormals);
        icpP2Plane.setMaximumIterations(30);
        icpP2Plane.setMaxCorrespondenceDistance(icpMaxCorr * 0.5f);  // 更严格的距离
        icpP2Plane.setTransformationEpsilon(1e-10);
        icpP2Plane.setEuclideanFitnessEpsilon(1e-9);
        
        pcl::PointCloud<PointNT> finalP2Plane;
        icpP2Plane.align(finalP2Plane, T);
        
        if (icpP2Plane.hasConverged())
        {
            T = icpP2Plane.getFinalTransformation();
            PrintProgress("    Point-to-Plane ICP polishing: %.6f\n", icpP2Plane.getFitnessScore());
        }
    }
    
    result.R.val[0][0] = T(0,0); result.R.val[0][1] = T(0,1); result.R.val[0][2] = T(0,2);
    result.R.val[1][0] = T(1,0); result.R.val[1][1] = T(1,1); result.R.val[1][2] = T(1,2);
    result.R.val[2][0] = T(2,0); result.R.val[2][1] = T(2,1); result.R.val[2][2] = T(2,2);
    result.T.val[0][0] = T(0,3);
    result.T.val[1][0] = T(1,3);
    result.T.val[2][0] = T(2,3);
    result.valid = true;
#else
    // 无PCL时退化为DirectICP
    result = RunDirectICP(source, target);
#endif
    
    result.timeSeconds = (double)(clock() - t0) / CLOCKS_PER_SEC;
    return result;
}

WarmStartResult MultiviewRobustGoICP::RunGICP(
    const std::vector<POINT3D>& source,
    const std::vector<POINT3D>& target)
{
    WarmStartResult result;
    result.R = Matrix::eye(3);
    result.T = Matrix::ones(3, 1) * 0;
    
    clock_t t0 = clock();
    
#ifdef HAVE_PCL
    using PointT = pcl::PointXYZ;
    using CloudT = pcl::PointCloud<PointT>;
    
    auto srcCloud = CloudT::Ptr(new CloudT);
    auto tgtCloud = CloudT::Ptr(new CloudT);
    
    for (const auto& p : source) srcCloud->push_back(PointT(p.x, p.y, p.z));
    for (const auto& p : target) tgtCloud->push_back(PointT(p.x, p.y, p.z));
    
    // 计算自适应参数
    float adaptiveVoxel = ComputeAdaptiveVoxelSizePCL(srcCloud, 0.01f);
    float gicpMaxCorr = adaptiveVoxel * 25.0f;  // GICP通常需要更大的搜索范围
    
    // 下采样用于法线计算
    auto srcDown = CloudT::Ptr(new CloudT);
    auto tgtDown = CloudT::Ptr(new CloudT);
    pcl::VoxelGrid<PointT> vg;
    vg.setLeafSize(adaptiveVoxel, adaptiveVoxel, adaptiveVoxel);
    vg.setInputCloud(srcCloud);
    vg.filter(*srcDown);
    vg.setInputCloud(tgtCloud);
    vg.filter(*tgtDown);
    
    Eigen::Matrix4f T = Eigen::Matrix4f::Identity();
    
    // ============================================
    // 真正的 Generalized ICP (GICP)
    // ============================================
    pcl::GeneralizedIterativeClosestPoint<PointT, PointT> gicp;
    
    // GICP 参数配置（使用自适应参数）
    gicp.setInputSource(srcCloud);
    gicp.setInputTarget(tgtCloud);
    gicp.setMaximumIterations(100);           // 最大迭代次数
    gicp.setTransformationEpsilon(1e-9);      // 收敛阈值
    gicp.setMaxCorrespondenceDistance(gicpMaxCorr);   // 自适应最大对应点距离
    gicp.setCorrespondenceRandomness(20);     // 对应点随机采样数
    gicp.setMaximumOptimizerIterations(20);   // 优化器最大迭代
    
    CloudT aligned;
    gicp.align(aligned);
    
    if (gicp.hasConverged())
    {
        T = gicp.getFinalTransformation();
        PrintProgress("    GICP converged with score: %.6f\n", gicp.getFitnessScore());
        
        // ============================================
        // Point-to-Plane ICP 最终抛光（提升配准精度）
        // ============================================
        {
            using PointNT = pcl::PointNormal;
            
            // 计算法线
            auto srcNormals = pcl::PointCloud<pcl::Normal>::Ptr(new pcl::PointCloud<pcl::Normal>);
            auto tgtNormals = pcl::PointCloud<pcl::Normal>::Ptr(new pcl::PointCloud<pcl::Normal>);
            
            pcl::NormalEstimation<PointT, pcl::Normal> ne;
            pcl::search::KdTree<PointT>::Ptr tree(new pcl::search::KdTree<PointT>());
            ne.setSearchMethod(tree);
            ne.setRadiusSearch(adaptiveVoxel * 3.0f);
            
            ne.setInputCloud(srcDown);
            ne.compute(*srcNormals);
            ne.setInputCloud(tgtDown);
            ne.compute(*tgtNormals);
            
            // 合并点云和法线
            auto srcWithNormals = pcl::PointCloud<PointNT>::Ptr(new pcl::PointCloud<PointNT>);
            auto tgtWithNormals = pcl::PointCloud<PointNT>::Ptr(new pcl::PointCloud<PointNT>);
            
            pcl::concatenateFields(*srcDown, *srcNormals, *srcWithNormals);
            pcl::concatenateFields(*tgtDown, *tgtNormals, *tgtWithNormals);
            
            // Point-to-Plane ICP
            float icpMaxCorr = adaptiveVoxel * 2.5f;
            pcl::IterativeClosestPointWithNormals<PointNT, PointNT> icpP2Plane;
            icpP2Plane.setInputSource(srcWithNormals);
            icpP2Plane.setInputTarget(tgtWithNormals);
            icpP2Plane.setMaximumIterations(30);
            icpP2Plane.setMaxCorrespondenceDistance(icpMaxCorr * 0.5f);
            icpP2Plane.setTransformationEpsilon(1e-10);
            icpP2Plane.setEuclideanFitnessEpsilon(1e-9);
            
            pcl::PointCloud<PointNT> finalP2Plane;
            icpP2Plane.align(finalP2Plane, T);
            
            if (icpP2Plane.hasConverged())
            {
                T = icpP2Plane.getFinalTransformation();
                PrintProgress("    Point-to-Plane ICP polishing: %.6f\n", icpP2Plane.getFitnessScore());
            }
        }
        
        result.R.val[0][0] = T(0,0); result.R.val[0][1] = T(0,1); result.R.val[0][2] = T(0,2);
        result.R.val[1][0] = T(1,0); result.R.val[1][1] = T(1,1); result.R.val[1][2] = T(1,2);
        result.R.val[2][0] = T(2,0); result.R.val[2][1] = T(2,1); result.R.val[2][2] = T(2,2);
        result.T.val[0][0] = T(0,3);
        result.T.val[1][0] = T(1,3);
        result.T.val[2][0] = T(2,3);
        result.valid = true;
    }
    else
    {
        PrintProgress("    GICP did not converge\n");
        result.valid = false;
    }
#else
    // 无PCL时退化为DirectICP
    result = RunDirectICP(source, target);
#endif
    
    result.timeSeconds = (double)(clock() - t0) / CLOCKS_PER_SEC;
    return result;
}