#include "robust_goicp.h"

// ========================
// ========================
// robust_goicp.cpp 是 RobustGoICP 的实现文件。
// 目标：在保持原 GoICP 不变的前提下，实现一个“鲁棒版”的全局配准：
// - 仍然使用 GoICP 的双层 Branch-and-Bound 框架（外层旋转、内层平移）
// - 目标函数换成 Welsch loss（对离群点更鲁棒）
// - 下界采用两阶段（Stage1 DT 快速松下界；Stage2 KDTree+球冠更紧下界）
// - 增加大量调试输出与硬预算，避免运行卡死

#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdarg>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <algorithm>

// --- PCL 1.8.1 (prebuilt) compatibility for newer MSVC ---
// Keep this before any PCL headers.
#ifdef HAVE_PCL
  #ifndef PCL_NO_PRECOMPILE
    #define PCL_NO_PRECOMPILE
  #endif
  #ifdef _WIN32
    #ifndef NOMINMAX
      #define NOMINMAX
    #endif
    #ifndef _USE_MATH_DEFINES
      #define _USE_MATH_DEFINES
    #endif
  #endif
#endif

#ifdef HAVE_PCL
  // ========================
  // PCL 相关说明
  // ========================
  // 这里用 PCL 做热启动（warm-start）：
  //   1) FPFH + RANSAC（SampleConsensusPrerejective）做粗配准
  //   2) ICP 再做一次 refine
  // 目的：给 Outer/Inner BnB 一个更小的初始上界 optError，提升剪枝效率。
  #include <pcl/point_cloud.h>
  #include <pcl/point_types.h>
  #include <pcl/search/kdtree.h>
  #include <pcl/features/normal_3d.h>
  #include <pcl/features/fpfh.h>
  #include <pcl/filters/voxel_grid.h>
  #include <pcl/registration/sample_consensus_prerejective.h>
  #include <pcl/registration/icp.h>
#endif

#ifdef _WIN32
  #include <direct.h>
#else
  #include <sys/stat.h>
#endif


// Use header-defined MAXROTLEVEL if present
#ifndef MAXROTLEVEL
#define MAXROTLEVEL 20
#endif

static inline float clampf(float v, float lo, float hi)
{
    return (v < lo) ? lo : (v > hi) ? hi : v;
}

// dbg_printf：统一的调试打印（debug=false 时不会输出）
static inline void dbg_printf(bool enabled, const char* fmt, ...)
{
    if(!enabled) return;
    va_list args;
    va_start(args, fmt);
    vfprintf(stdout, fmt, args);
    va_end(args);
    fflush(stdout);
}

// 打印 R,t 的简略版本（用于快速定位 warm-start 等）
static inline void PrintMatrixRtBrief(const Matrix& R, const Matrix& t)
{
    printf("R=[%.6f %.6f %.6f; %.6f %.6f %.6f; %.6f %.6f %.6f] t=[%.6f %.6f %.6f]\n",
        R.val[0][0], R.val[0][1], R.val[0][2],
        R.val[1][0], R.val[1][1], R.val[1][2],
        R.val[2][0], R.val[2][1], R.val[2][2],
        t.val[0][0], t.val[1][0], t.val[2][0]);
}

// bbox 工具：用于诊断模型/数据尺度是否一致，进而影响 transBox 设置
static inline void UpdateBBox(float x, float y, float z, float& minx, float& miny, float& minz, float& maxx, float& maxy, float& maxz)
{
    if(x < minx) minx = x;
    if(y < miny) miny = y;
    if(z < minz) minz = z;
    if(x > maxx) maxx = x;
    if(y > maxy) maxy = y;
    if(z > maxz) maxz = z;
}

static inline void PrintBBox(const char* tag, float minx, float miny, float minz, float maxx, float maxy, float maxz)
{
    printf("%s bbox: min=[%.6f %.6f %.6f] max=[%.6f %.6f %.6f] extent=[%.6f %.6f %.6f]\n",
           tag,
           minx, miny, minz,
           maxx, maxy, maxz,
           (maxx - minx), (maxy - miny), (maxz - minz));
}

// 计算PCL点云的自适应体素大小，避免VoxelGrid溢出
#ifdef HAVE_PCL
static float ComputeAdaptiveVoxelSizePCL(const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud, float ratio = 0.01f)
{
    if (cloud->empty()) return 0.01f;
    
    float minx = 1e30f, miny = 1e30f, minz = 1e30f;
    float maxx = -1e30f, maxy = -1e30f, maxz = -1e30f;
    
    for (const auto& p : cloud->points)
    {
        if (p.x < minx) minx = p.x;
        if (p.y < miny) miny = p.y;
        if (p.z < minz) minz = p.z;
        if (p.x > maxx) maxx = p.x;
        if (p.y > maxy) maxy = p.y;
        if (p.z > maxz) maxz = p.z;
    }
    
    float extent = std::max({maxx - minx, maxy - miny, maxz - minz});
    float voxelSize = extent * ratio;
    
    // 确保最小体素大小为1e-6（避免数值问题）
    return std::max(voxelSize, 1e-6f);
}
#endif

static inline void WriteTransformedPointsTxt(const std::string& path, const POINT3D* pData, int Nd, const Matrix& R, const Matrix& t)
{
    std::ofstream ofs(path.c_str(), std::ios::out);
    if(!ofs.is_open()) return;
    ofs << Nd << "\n";
    for(int i = 0; i < Nd; ++i)
    {
        float x = R.val[0][0]*pData[i].x + R.val[0][1]*pData[i].y + R.val[0][2]*pData[i].z + t.val[0][0];
        float y = R.val[1][0]*pData[i].x + R.val[1][1]*pData[i].y + R.val[1][2]*pData[i].z + t.val[1][0];
        float z = R.val[2][0]*pData[i].x + R.val[2][1]*pData[i].y + R.val[2][2]*pData[i].z + t.val[2][0];
        ofs << x << " " << y << " " << z << "\n";
    }
}

RobustGoICP::RobustGoICP()
{
    // 与原 GoICP 一致的初始搜索盒
    // rotation：轴角向量在 [-pi,pi]^3，w=2pi 表示整块空间
    initNodeRot.a = -PI;
    initNodeRot.b = -PI;
    initNodeRot.c = -PI;
    initNodeRot.w = 2 * PI;
    initNodeRot.l = 0;
    initNodeRot.lb = 0;

    // translation：默认 [-0.5,0.5]^3，只是占位；实际会在 warm-start 后根据 bbox 自动重设
    initNodeTrans.x = -0.5f;
    initNodeTrans.y = -0.5f;
    initNodeTrans.z = -0.5f;
    initNodeTrans.w = 1.0f;
    initNodeTrans.lb = 0;

    optR = Matrix::eye(3);
    optT = Matrix::ones(3, 1) * 0;

    externalInitR = Matrix::eye(3);
    externalInitT = Matrix::ones(3, 1) * 0;
}

void RobustGoICP::DebugPrintHeaderOnce()
{
    static bool printed = false;
    if(printed) return;
    printed = true;

    dbg_printf(debug,
        "[RobustGoICP] Debug ON | timeLimit=%.2fs maxOuterPops=%lld maxInnerPops=%lld maxRotLevel=%d minTransWidth=%.6g\n",
        timeLimitSec, maxOuterPops, maxInnerPops, maxRotLevel, (double)minTransWidth);
}

void RobustGoICP::DebugPrintState(const char* tag) const
{
    dbg_printf(debug,
        "[RobustGoICP][%s] t=%.3fs optError=%.6g outerPops=%lld innerPops=%lld gen=%lld prune1=%lld stage2=%lld prune2=%lld\n",
        tag, ElapsedSec(), (double)optError, nodesPopped, innerPops, nodesGenerated,
        nodesPrunedStage1, stage2TriggerCount, nodesPrunedStage2);
}

void RobustGoICP::BuildDT()
{
    // BuildDT：用 model 点云构建 3D 距离变换（DT），用于快速查询最近距离。
    // 注意：原 GoICP 里 malloc+delete 混用，这里修成 free。
    double* x = (double*)malloc(sizeof(double) * Nm);
    double* y = (double*)malloc(sizeof(double) * Nm);
    double* z = (double*)malloc(sizeof(double) * Nm);
    for(int i = 0; i < Nm; ++i)
    {
        x[i] = pModel[i].x;
        y[i] = pModel[i].y;
        z[i] = pModel[i].z;
    }
    dt.Build(x, y, z, Nm);
    free(x);
    free(y);
    free(z);
}

void RobustGoICP::BuildKDTree()
{
    // Stage2 使用 KDTree 对 model 做最近邻搜索（比 DT 更稳定/几何更适配球冠公式）
    if(kdtree_)
    {
        delete kdtree_;
        kdtree_ = nullptr;
    }

    modelCloud_.x.resize(Nm);
    modelCloud_.y.resize(Nm);
    modelCloud_.z.resize(Nm);
    for(int i = 0; i < Nm; ++i)
    {
        modelCloud_.x[i] = pModel[i].x;
        modelCloud_.y[i] = pModel[i].y;
        modelCloud_.z[i] = pModel[i].z;
    }

    kdtree_ = new KDTree(3, modelCloud_, nanoflann::KDTreeSingleIndexAdaptorParams(10));
    kdtree_->buildIndex();
}

void RobustGoICP::Initialize()
{
    // 初始化：分配临时缓存，并预计算 maxRotDis（每层旋转不确定性引起的最大位移半径）
    if(doTrim)
        inlierNum_ = (int)(Nd * (1.0f - trimFraction));
    else
        inlierNum_ = Nd;

    if(inlierNum_ <= 0)
        inlierNum_ = Nd;

    normData_ = (float*)malloc(sizeof(float) * Nd);
    minDis_ = (float*)malloc(sizeof(float) * Nd);
    pDataTemp_ = (POINT3D*)malloc(sizeof(POINT3D) * Nd);

    for(int i = 0; i < Nd; ++i)
    {
        float x = pData[i].x, y = pData[i].y, z = pData[i].z;
        normData_[i] = std::sqrt(x * x + y * y + z * z);
    }

    // maxRotDis_[lvl][i]：在第 lvl 层旋转 cell 内，点 i 因旋转不确定导致的最大偏移半径（上界）
    maxRotDis_ = new float*[MAXROTLEVEL];
    for(int lvl = 0; lvl < MAXROTLEVEL; ++lvl)
    {
        maxRotDis_[lvl] = (float*)malloc(sizeof(float) * Nd);
        float sigma = initNodeRot.w / std::pow(2.0f, (float)lvl) / 2.0f;
        float maxAngle = SQRT3 * sigma;
        if(maxAngle > PI) maxAngle = PI;
        float rotRadiusFactor = 2.0f * std::sin(maxAngle / 2.0f);
        for(int i = 0; i < Nd; ++i)
            maxRotDis_[lvl][i] = rotRadiusFactor * normData_[i];
    }

    BuildKDTree();
}

void RobustGoICP::Clear()
{
    if(pDataTemp_) free(pDataTemp_);
    if(normData_) free(normData_);
    if(minDis_) free(minDis_);

    if(maxRotDis_)
    {
        for(int lvl = 0; lvl < MAXROTLEVEL; ++lvl)
            if(maxRotDis_[lvl]) free(maxRotDis_[lvl]);
        delete[] maxRotDis_;
        maxRotDis_ = nullptr;
    }

    if(kdtree_)
    {
        delete kdtree_;
        kdtree_ = nullptr;
    }
}

// Rename: RunS4PCS_Stub -> RunFPFHRansac (FPFH+RANSAC coarse alignment + ICP refine)
void RobustGoICP::RunFPFHRansac(Matrix& R, Matrix& t)
{
#ifdef HAVE_PCL
    // FPFH + RANSAC (SampleConsensusPrerejective) coarse alignment, then ICP refine.
    // This is used as a warm-start to tighten the initial upper bound and avoid very slow BnB.
    using PointT = pcl::PointXYZ;
    using CloudT = pcl::PointCloud<PointT>;

    auto model = CloudT::Ptr(new CloudT);
    auto data  = CloudT::Ptr(new CloudT);
    model->reserve(static_cast<size_t>(Nm));
    data->reserve(static_cast<size_t>(Nd));

    for(int i = 0; i < Nm; ++i) model->push_back(PointT(pModel[i].x, pModel[i].y, pModel[i].z));
    for(int i = 0; i < Nd; ++i) data->push_back(PointT(pData[i].x, pData[i].y, pData[i].z));

    // 使用自适应体素大小进行下采样（避免VoxelGrid溢出）
    float adaptiveVoxel = ComputeAdaptiveVoxelSizePCL(model, 0.01f);
    dbg_printf(debug, "[RunFPFHRansac] Adaptive voxel size: %.6f\n", adaptiveVoxel);
    
    auto model_ds = CloudT::Ptr(new CloudT);
    auto data_ds  = CloudT::Ptr(new CloudT);
    {
        pcl::VoxelGrid<PointT> vg;
        vg.setLeafSize(adaptiveVoxel, adaptiveVoxel, adaptiveVoxel);
        vg.setInputCloud(model);
        vg.filter(*model_ds);
        vg.setInputCloud(data);
        vg.filter(*data_ds);
    }
    
    dbg_printf(debug, "[RunFPFHRansac] After downsample: model=%d, data=%d\n", 
               (int)model_ds->size(), (int)data_ds->size());

    // Estimate normals
    using NormalT = pcl::Normal;
    auto model_n = pcl::PointCloud<NormalT>::Ptr(new pcl::PointCloud<NormalT>);
    auto data_n  = pcl::PointCloud<NormalT>::Ptr(new pcl::PointCloud<NormalT>);
    {
        pcl::NormalEstimation<PointT, NormalT> ne;
        ne.setKSearch(20);
        auto tree = pcl::search::KdTree<PointT>::Ptr(new pcl::search::KdTree<PointT>);
        ne.setSearchMethod(tree);

        ne.setInputCloud(model_ds);
        ne.compute(*model_n);

        ne.setInputCloud(data_ds);
        ne.compute(*data_n);
    }

    // Compute FPFH（使用自适应搜索半径）
    float fpfhRadius = adaptiveVoxel * 5.0f;
    using FeatureT = pcl::FPFHSignature33;
    auto model_f = pcl::PointCloud<FeatureT>::Ptr(new pcl::PointCloud<FeatureT>);
    auto data_f  = pcl::PointCloud<FeatureT>::Ptr(new pcl::PointCloud<FeatureT>);
    {
        pcl::FPFHEstimation<PointT, NormalT, FeatureT> fe;
        fe.setRadiusSearch(fpfhRadius);
        auto tree = pcl::search::KdTree<PointT>::Ptr(new pcl::search::KdTree<PointT>);
        fe.setSearchMethod(tree);

        fe.setInputCloud(model_ds);
        fe.setInputNormals(model_n);
        fe.compute(*model_f);

        fe.setInputCloud(data_ds);
        fe.setInputNormals(data_n);
        fe.compute(*data_f);
    }

    Eigen::Matrix4f T = Eigen::Matrix4f::Identity();

    // Coarse alignment（使用自适应参数）
    float sacMaxCorr = adaptiveVoxel * 5.0f;
    {
        pcl::SampleConsensusPrerejective<PointT, PointT, FeatureT> sac;
        sac.setInputSource(data_ds);
        sac.setSourceFeatures(data_f);
        sac.setInputTarget(model_ds);
        sac.setTargetFeatures(model_f);
        sac.setMaximumIterations(30000);
        sac.setNumberOfSamples(3);
        sac.setCorrespondenceRandomness(5);
        sac.setSimilarityThreshold(0.9f);
        sac.setMaxCorrespondenceDistance(sacMaxCorr);
        sac.setInlierFraction(0.25f);

        CloudT aligned;
        sac.align(aligned);
        if(sac.hasConverged())
            T = sac.getFinalTransformation();
    }

    // ICP refine on full clouds（使用自适应参数）
    float icpMaxCorr = adaptiveVoxel * 5.0f;
    {
        pcl::IterativeClosestPoint<PointT, PointT> icp;
        icp.setInputSource(data);
        icp.setInputTarget(model);
        icp.setMaximumIterations(50);
        icp.setMaxCorrespondenceDistance(icpMaxCorr);
        icp.setTransformationEpsilon(1e-9);
        icp.setEuclideanFitnessEpsilon(1e-8);

        CloudT aligned;
        icp.align(aligned, T);
        if(icp.hasConverged())
            T = icp.getFinalTransformation();
    }

    // Convert Eigen 4x4 to Matrix R (3x3) and t (3x1)
    R = Matrix::eye(3);
    t = Matrix::ones(3, 1) * 0;
    R.val[0][0] = T(0,0); R.val[0][1] = T(0,1); R.val[0][2] = T(0,2);
    R.val[1][0] = T(1,0); R.val[1][1] = T(1,1); R.val[1][2] = T(1,2);
    R.val[2][0] = T(2,0); R.val[2][1] = T(2,1); R.val[2][2] = T(2,2);
    t.val[0][0] = T(0,3);
    t.val[1][0] = T(1,3);
    t.val[2][0] = T(2,3);
    return;
#else
    // Fallback: identity.
    R = Matrix::eye(3);
    t = Matrix::ones(3, 1) * 0;
#endif
}

void RobustGoICP::ComputeFitnessAndInlierRMSE_DT(
    const Matrix& R,
    const Matrix& t,
    float inlierTau,
    float& outFitness,
    float& outInlierRMSE,
    int& outInliers)
{
    outFitness = 0.0f;
    outInlierRMSE = 1e30f;
    outInliers = 0;

    if(Nd <= 0) return;
    if(inlierTau <= 0.0f) return;

    double inlierSSE = 0.0;
    int inliers = 0;

    for(int i = 0; i < Nd; ++i)
    {
        const POINT3D& p = pData[i];
        float x = R.val[0][0] * p.x + R.val[0][1] * p.y + R.val[0][2] * p.z + t.val[0][0];
        float y = R.val[1][0] * p.x + R.val[1][1] * p.y + R.val[1][2] * p.z + t.val[1][0];
        float z = R.val[2][0] * p.x + R.val[2][1] * p.y + R.val[2][2] * p.z + t.val[2][0];

        // dt.Distance returns Euclidean distance
        dtQueryCount++;
        float d = dt.Distance(x, y, z);

        if(d <= inlierTau)
        {
            inliers++;
            inlierSSE += (double)d * (double)d;
        }
    }

    outInliers = inliers;
    outFitness = (float)inliers / (float)Nd;
    if(inliers > 0)
        outInlierRMSE = (float)std::sqrt(inlierSSE / (double)inliers);
}

float RobustGoICP::EvaluateEnergyDT(const Matrix& R_eval, const Matrix& t_eval)
{
    // 计算给定位姿下的能量/误差。
    // 说明：robust_useL2 需要与 InnerBnB 的 UB、Stage1/Stage2 的 LB 保持一致，否则会出现量纲不一致。

    float energy = 0.0f;
    for(int i = 0; i < Nd; ++i)
    {
        const POINT3D& p = pData[i];
        float x = R_eval.val[0][0] * p.x + R_eval.val[0][1] * p.y + R_eval.val[0][2] * p.z + t_eval.val[0][0];
        float y = R_eval.val[1][0] * p.x + R_eval.val[1][1] * p.y + R_eval.val[1][2] * p.z + t_eval.val[1][0];
        float z = R_eval.val[2][0] * p.x + R_eval.val[2][1] * p.y + R_eval.val[2][2] * p.z + t_eval.val[2][0];
        dtQueryCount++;
        float d = dt.Distance(x, y, z);
        minDis_[i] = d;
    }

    if(doTrim)
        intro_select(minDis_, 0, Nd - 1, inlierNum_ - 1);

#if 0
    // ===== Welsch (robust) =====
    for(int i = 0; i < inlierNum_; ++i)
        energy += WelschLossFromD2(minDis_[i] * minDis_[i]);
#else
    // ===== L2 SSE (default for paper comparison) =====
    for(int i = 0; i < inlierNum_; ++i)
        energy += (minDis_[i] * minDis_[i]);
#endif

    // runtime switch: config can override
    if(!robust_useL2)
    {
        float e2 = 0.0f;
        for(int i = 0; i < inlierNum_; ++i)
            e2 += WelschLossFromD2(minDis_[i] * minDis_[i]);
        return e2;
    }

    return energy;
}

RobustGoICP::EvalMetrics RobustGoICP::EvaluateMetricsDT(
    DT3D* dtPtr,
    const POINT3D* pData,
    int Nd,
    const Matrix& R,
    const Matrix& t,
    float trimFraction,
    bool doTrim,
    float overlapTauRatio,
    bool clampOverlapTau,
    float overlapTauMin,
    float overlapTauMax,
    bool useEstimatedTrimForEval)
{
    EvalMetrics m;
    if(!dtPtr || !pData || Nd <= 0) return m;

    m.N = Nd;

    // bbox diag of transformed data (scale proxy)
    float minx = 1e30f, miny = 1e30f, minz = 1e30f;
    float maxx = -1e30f, maxy = -1e30f, maxz = -1e30f;

    std::vector<float> dists;
    dists.resize((size_t)Nd);

    double sse = 0.0;
    int inliers = 0;
    double inlierSSE = 0.0;

    // first pass: compute distances and bbox
    for(int i = 0; i < Nd; ++i)
    {
        const POINT3D& p = pData[i];
        float x = R.val[0][0]*p.x + R.val[0][1]*p.y + R.val[0][2]*p.z + t.val[0][0];
        float y = R.val[1][0]*p.x + R.val[1][1]*p.y + R.val[1][2]*p.z + t.val[1][0];
        float z = R.val[2][0]*p.x + R.val[2][1]*p.y + R.val[2][2]*p.z + t.val[2][0];

        // bbox
        if(x < minx) minx = x; if(y < miny) miny = y; if(z < minz) minz = z;
        if(x > maxx) maxx = x; if(y > maxy) maxy = y; if(z > maxz) maxz = z;

        float d = dtPtr->Distance(x,y,z);
        dists[(size_t)i] = d;
        sse += (double)d * (double)d;
    }

    float ex = maxx - minx;
    float ey = maxy - miny;
    float ez = maxz - minz;
    m.bboxDiag = std::sqrt(ex*ex + ey*ey + ez*ez);

    // tau
    float tau = m.bboxDiag * overlapTauRatio;
    if(clampOverlapTau)
    {
        if(tau < overlapTauMin) tau = overlapTauMin;
        if(tau > overlapTauMax) tau = overlapTauMax;
    }
    m.tau = tau;

    // inlier stats by tau
    if(tau > 0)
    {
        for(int i = 0; i < Nd; ++i)
        {
            float d = dists[(size_t)i];
            if(d <= tau)
            {
                inliers++;
                inlierSSE += (double)d * (double)d;
            }
        }
    }

    m.inlierK = inliers;
    m.inlierRatio = (Nd > 0) ? ((float)inliers / (float)Nd) : 0.0f;

    // full SSE/MSE/RMSE
    m.sse = sse;
    m.mse = (Nd > 0) ? (sse / (double)Nd) : 0.0;
    m.rmse = (m.mse > 0.0) ? std::sqrt(m.mse) : 0.0;

    // inlier SSE/MSE/RMSE
    m.inlierSSE = inlierSSE;
    m.inlierMSE = (inliers > 0) ? (inlierSSE / (double)inliers) : 0.0;
    m.inlierRMSE = (m.inlierMSE > 0.0) ? std::sqrt(m.inlierMSE) : 0.0;

    // trimmed SSE/MSE/RMSE
    int k = Nd;
    if(useEstimatedTrimForEval)
    {
        k = inliers;
    }
    else if(doTrim)
    {
        k = (int)(Nd * (1.0f - trimFraction));
    }
    if(k <= 0) k = 0;
    if(k > Nd) k = Nd;

    if(k == 0)
    {
        m.trimmedSSE = 0.0;
        m.trimmedMSE = 0.0;
        m.trimmedRMSE = 0.0;
        return m;
    }

    // nth_element on squared distances
    std::vector<double> d2;
    d2.resize((size_t)Nd);
    for(int i = 0; i < Nd; ++i)
    {
        double dd = (double)dists[(size_t)i];
        d2[(size_t)i] = dd*dd;
    }

    std::nth_element(d2.begin(), d2.begin() + (k - 1), d2.end());
    // sum the smallest k without full sort
    double trimmedSSE = 0.0;
    // partition guaranteed: first k elements are <= kth element, but not sorted
    for(int i = 0; i < k; ++i) trimmedSSE += d2[(size_t)i];

    m.trimmedSSE = trimmedSSE;
    m.trimmedMSE = trimmedSSE / (double)k;
    m.trimmedRMSE = (m.trimmedMSE > 0.0) ? std::sqrt(m.trimmedMSE) : 0.0;

    return m;
}

float RobustGoICP::LowerBoundStage1_DT(const ROTNODE& nodeRot, const TRANSNODE& nodeTrans, float currentBest, bool& pruned)
{
    // Stage1：DT 松下界
    pruned = false;

    float transCorner = SQRT3 / 2.0f * nodeTrans.w;

    float sum = 0.0f;
    for(int i = 0; i < Nd; ++i)
    {
        float x = pDataTemp_[i].x + (nodeTrans.x + nodeTrans.w / 2.0f);
        float y = pDataTemp_[i].y + (nodeTrans.y + nodeTrans.w / 2.0f);
        float z = pDataTemp_[i].z + (nodeTrans.z + nodeTrans.w / 2.0f);
        dtQueryCount++;
        float d = dt.Distance(x, y, z);

        float rotR = maxRotDis_[nodeRot.l][i];
        float lb_dist = d - rotR - transCorner;
        if(lb_dist < 0) lb_dist = 0;

#if 0
        sum += WelschLossFromD2(lb_dist * lb_dist);
#else
        sum += (lb_dist * lb_dist);
#endif
        if(!robust_useL2)
        {
            // 覆盖为 Welsch（保持与 UB/Init 一致）
            sum -= (lb_dist * lb_dist);
            sum += WelschLossFromD2(lb_dist * lb_dist);
        }

        // early-exit：目前不做 trim 时安全；如果部分和已超过当前最好上界，直接返回用于剪枝
        if(earlyExitOnBest && !doTrim && sum > currentBest)
        {
            pruned = true;
            return INFINITY;
        }
    }

    return sum;
}

float RobustGoICP::LowerBoundStage2_SphericalCap(const ROTNODE& nodeRot, const TRANSNODE& nodeTrans)
{
    // Stage2：KDTree + 球冠几何下界（更紧但更慢）

    float delta_r = nodeRot.w / 2.0f;
    float beta = SQRT3 * delta_r;
    if(beta > PI) beta = PI;

    float delta_t = nodeTrans.w / 2.0f;
    float rho_trans = SQRT3 * delta_t;

    const float cx = nodeTrans.x + nodeTrans.w / 2.0f;
    const float cy = nodeTrans.y + nodeTrans.w / 2.0f;
    const float cz = nodeTrans.z + nodeTrans.w / 2.0f;

    float sum = 0.0f;

    float query[3];
    size_t ret_index = 0;
    float out_dist_sqr = 0;
    nanoflann::KNNResultSet<float> resultSet(1);

    for(int i = 0; i < Nd; ++i)
    {
        const float xrx = pDataTemp_[i].x;
        const float xry = pDataTemp_[i].y;
        const float xrz = pDataTemp_[i].z;

        query[0] = xrx + cx;
        query[1] = xry + cy;
        query[2] = xrz + cz;

        resultSet.init(&ret_index, &out_dist_sqr);
        kdtree_->findNeighbors(resultSet, query, nanoflann::SearchParams(10));

        const float yx = modelCloud_.x[ret_index];
        const float yy = modelCloud_.y[ret_index];
        const float yz = modelCloud_.z[ret_index];

        const float ytx = yx - cx;
        const float yty = yy - cy;
        const float ytz = yz - cz;

        const float nx = std::sqrt(xrx * xrx + xry * xry + xrz * xrz);
        const float ny = std::sqrt(ytx * ytx + yty * yty + ytz * ytz);

        float dist_geo = 0.0f;
        if(nx < 1e-8f || ny < 1e-8f)
        {
            dist_geo = std::fabs(nx - ny) - rho_trans;
        }
        else
        {
            float dot = xrx * ytx + xry * yty + xrz * ytz;
            float c = clampf(dot / (nx * ny), -1.0f, 1.0f);
            float alpha = std::acos(c);

            if(alpha <= beta)
            {
                dist_geo = std::fabs(nx - ny) - rho_trans;
            }
            else
            {
                float ang = alpha - beta;
                float cs = std::cos(ang);
                float d2 = nx * nx + ny * ny - 2.0f * nx * ny * cs;
                if(d2 < 0) d2 = 0;
                dist_geo = std::sqrt(d2) - rho_trans;
            }
        }

        if(dist_geo < 0) dist_geo = 0;
#if 0
        sum += WelschLossFromD2(dist_geo * dist_geo);
#else
        sum += (dist_geo * dist_geo);
#endif
        if(!robust_useL2)
        {
            sum -= (dist_geo * dist_geo);
            sum += WelschLossFromD2(dist_geo * dist_geo);
        }
    }

    return sum;
}

float RobustGoICP::InnerBnB(const ROTNODE& rotNode, float* maxRotDisL, TRANSNODE* nodeTransOut)
{
    // InnerBnB：给定一个旋转节点 rotNode，搜索平移空间。
    // bestT 初始为全局 optError：平移节点如果连全局最优都比不过，没必要再深入。
    float bestT = optError;

    // Per-call Stage2 budget
    int stage2UsedThisCall = 0;

    long long innerPopsThisCall = 0; // 每次 InnerBnB 调用单独计数，用于 budget
    bool reportedStop = false;

    std::priority_queue<TRANSNODE> queueTrans;
    queueTrans.push(initNodeTrans);

    TRANSNODE nodeParent, node;

    while(!queueTrans.empty())
    {
        innerPops++;
        innerPopsThisCall++;

        // ===== 硬预算：避免卡死 =====
        if(timeLimitSec > 0 && ElapsedSec() > timeLimitSec)
        {
            if(!reportedStop)
            {
                //dbg_printf(debug, "[RobustGoICP][InnerBnB] TIME LIMIT reached (%.3fs). stop inner search.\n", ElapsedSec());
                reportedStop = true;
            }
            break;
        }
        if(maxInnerPops > 0 && innerPopsThisCall >= maxInnerPops)
        {
            if(!reportedStop)
            {
                dbg_printf(debug, "[RobustGoICP][InnerBnB] maxInnerPops reached (%lld). stop inner search.\n", innerPopsThisCall);
                reportedStop = true;
            }
            break;
        }

        // 调试打印：观察队列大小、当前最优 bestT 等
        if(debug && debugEveryInnerPops > 0 && (innerPopsThisCall % debugEveryInnerPops == 0))
        {
            dbg_printf(debug,
                "[RobustGoICP][InnerBnB] pops=%lld queue=%zu bestT=%.6g rotL=%d transW=%.6g\n",
                innerPopsThisCall, (size_t)queueTrans.size(), (double)bestT, rotNode.l, (double)queueTrans.top().w);
        }

        nodeParent = queueTrans.top();
        queueTrans.pop();

        // 如果该节点下界已经不可能更好，则剪枝
        if(bestT <= nodeParent.lb)
            continue;

        // 平移 cell 已足够小，不再细分（降低搜索深度）
        if(nodeParent.w <= minTransWidth)
            continue;

        // 子节点：8 分割（octree）
        node.w = nodeParent.w / 2.0f;
        for(int j = 0; j < 8; ++j)
        {
            node.x = nodeParent.x + (j & 1) * node.w;
            node.y = nodeParent.y + ((j >> 1) & 1) * node.w;
            node.z = nodeParent.z + ((j >> 2) & 1) * node.w;

            float cx = node.x + node.w / 2.0f;
            float cy = node.y + node.w / 2.0f;
            float cz = node.z + node.w / 2.0f;

            // ===== Single DT pass: compute UB and keep per-point DT distances for LB1 reuse =====
            const float transCorner = SQRT3 / 2.0f * node.w;
            float ub = 0.0f;
            bool ubEarlyBreak = false;
            for(int i = 0; i < Nd; ++i)
            {
                dtQueryCount++;
                float d = dt.Distance(pDataTemp_[i].x + cx, pDataTemp_[i].y + cy, pDataTemp_[i].z + cz);
                minDis_[i] = d; // reuse buffer

#if 0
                ub += WelschLossFromD2(d * d);
#else
                ub += (d * d);
#endif
                if(!robust_useL2)
                {
                    ub -= (d * d);
                    ub += WelschLossFromD2(d * d);
                }

                if(earlyExitOnBest && !doTrim && ub > bestT)
                {
                    ubEarlyBreak = true;
                    break;
                }
            }

            // If we early-broke UB summation, minDis_ is only partially filled.
            // In that case, LB1/Stage2 are meaningless for pruning; just skip pushing this node.
            if(ubEarlyBreak)
                continue;

            if(ub < bestT)
            {
                bestT = ub;
                ubImproveCount++;
                if(nodeTransOut) *nodeTransOut = node;
            }

            // ===== LB: Stage-1 (DT + balls) computed from the same minDis_ distances =====
            float lb1 = 0.0f;
            for(int i = 0; i < Nd; ++i)
            {
                float d = minDis_[i];
                float rotR = (maxRotDisL ? maxRotDisL[i] : 0.0f);
                float lb_dist = d - rotR - transCorner;
                if(lb_dist < 0) lb_dist = 0;

#if 0
                lb1 += WelschLossFromD2(lb_dist * lb_dist);
#else
                lb1 += (lb_dist * lb_dist);
#endif
                if(!robust_useL2)
                {
                    lb1 -= (lb_dist * lb_dist);
                    lb1 += WelschLossFromD2(lb_dist * lb_dist);
                }

                if(earlyExitOnBest && !doTrim && lb1 > bestT)
                    break;
            }

            // Stage1 pruning
            if(lb1 >= bestT)
            {
                nodesPrunedStage1++;
                stage2SkippedByLB++;
                continue;
            }

            float lb = lb1;

            // ===== Stage-2 trigger: sparse + strong conditions + budget =====
            // Only when translation cell is small enough AND LB1 is already close to bestT.
            const bool stage2SizeOk = (maxRotDisL != nullptr && node.w <= stage2EnableTransW);
            if(stage2SizeOk)
            {
                // margin check
                const float marginAbs = stage2MarginIsRatio ? (stage2Margin * bestT) : stage2Margin;
                if((bestT - lb1) < marginAbs)
                {
                    if(maxStage2PerInner <= 0 || stage2UsedThisCall < maxStage2PerInner)
                    {
                        stage2UsedThisCall++;
                        stage2TriggerCount++;

                        // Stage2 early-exit: if partial sum already > bestT (and no trim), stop.
                        float lb2 = 0.0f;
                        {
                            float delta_r = rotNode.w / 2.0f;
                            float beta = SQRT3 * delta_r;
                            if(beta > PI) beta = PI;

                            float delta_t = node.w / 2.0f;
                            float rho_trans = SQRT3 * delta_t;

                            const float ccx = cx;
                            const float ccy = cy;
                            const float ccz = cz;

                            float query[3];
                            size_t ret_index = 0;
                            float out_dist_sqr = 0;
                            nanoflann::KNNResultSet<float> resultSet(1);

                            for(int i = 0; i < Nd; ++i)
                            {
                                const float xrx = pDataTemp_[i].x;
                                const float xry = pDataTemp_[i].y;
                                const float xrz = pDataTemp_[i].z;

                                query[0] = xrx + ccx;
                                query[1] = xry + ccy;
                                query[2] = xrz + ccz;

                                resultSet.init(&ret_index, &out_dist_sqr);
                                kdtree_->findNeighbors(resultSet, query, nanoflann::SearchParams(10));

                                const float yx = modelCloud_.x[ret_index];
                                const float yy = modelCloud_.y[ret_index];
                                const float yz = modelCloud_.z[ret_index];

                                const float ytx = yx - ccx;
                                const float yty = yy - ccy;
                                const float ytz = yz - ccz;

                                const float nx = std::sqrt(xrx * xrx + xry * xry + xrz * xrz);
                                const float ny = std::sqrt(ytx * ytx + yty * yty + ytz * ytz);

                                float dist_geo = 0.0f;
                                if(nx < 1e-8f || ny < 1e-8f)
                                {
                                    dist_geo = std::fabs(nx - ny) - rho_trans;
                                }
                                else
                                {
                                    float dot = xrx * ytx + xry * yty + xrz * ytz;
                                    float c = clampf(dot / (nx * ny), -1.0f, 1.0f);
                                    float alpha = std::acos(c);

                                    if(alpha <= beta)
                                    {
                                        dist_geo = std::fabs(nx - ny) - rho_trans;
                                    }
                                    else
                                    {
                                        float ang = alpha - beta;
                                        float cs = std::cos(ang);
                                        float d2 = nx * nx + ny * ny - 2.0f * nx * ny * cs;
                                        if(d2 < 0) d2 = 0;
                                        dist_geo = std::sqrt(d2) - rho_trans;
                                    }
                                }

                                if(dist_geo < 0) dist_geo = 0;
#if 0
                                lb2 += WelschLossFromD2(dist_geo * dist_geo);
#else
                                lb2 += (dist_geo * dist_geo);
#endif
                                if(!robust_useL2)
                                {
                                    lb2 -= (dist_geo * dist_geo);
                                    lb2 += WelschLossFromD2(dist_geo * dist_geo);
                                }

                                if(earlyExitOnBest && !doTrim && lb2 > bestT)
                                {
                                    stage2EarlyExitCount++;
                                    // Make sure it's > bestT so caller prunes
                                    lb2 = bestT + 1.0f;
                                    break;
                                }
                            }
                        }

                        if(lb2 > bestT)
                        {
                            nodesPrunedStage2++;
                            continue;
                        }
                        if(lb2 > lb) lb = lb2;
                    }
                    else
                    {
                        stage2SkippedByBudget++;
                    }
                }
                else
                {
                    stage2SkippedByMargin++;
                }
            }

            node.ub = ub;
            node.lb = lb;
            queueTrans.push(node);
            nodesGenerated++;
        }
    }

    return bestT;
}

float RobustGoICP::OuterBnB()
{
    DebugPrintHeaderOnce();
    DebugPrintState("start");

    // ===== Epsilon threshold =====
    // L2: match old GoICP => SSEThresh = MSEThresh * inlierNum
    // Welsch: use robustGapThresh (absolute objective gap), because MSEThresh*N has no clear meaning.
    const float epsL2 = MSEThresh * (float)inlierNum_;
    float eps = epsL2;
    if(!robust_useL2 && robustGapThresh > 0.0f)
        eps = robustGapThresh;

    const bool doSaveArtifacts = saveIntermediateResults && !outputDir.empty();

    // setup output dirs and logs (do this early so we can write checkpoint_init)
    std::string iterDir;
    if(doSaveArtifacts)
    {
#ifdef _WIN32
        _mkdir(outputDir.c_str());
#else
        mkdir(outputDir.c_str(), 0755);
#endif
        iterDir = outputDir + std::string("/") + std::string("iter_points");
#ifdef _WIN32
        _mkdir(iterDir.c_str());
#else
        mkdir(iterDir.c_str(), 0755);
#endif

        // checkpoint_init: 完全不做任何操作(单位位姿)下的点云
        {
            const Matrix Rinit = Matrix::eye(3);
            const Matrix Tinit = Matrix::ones(3,1) * 0;
            WriteTransformedPointsTxt(outputDir + std::string("/checkpoint_init.txt"), pData, Nd, Rinit, Tinit);

            // also write to iter_points/checkpoint_000000.txt to align with old GoICP
            char chk0[512];
            _snprintf(chk0, sizeof(chk0), "%s/checkpoint_%06d.txt", iterDir.c_str(), 0);
            WriteTransformedPointsTxt(std::string(chk0), pData, Nd, Rinit, Tinit);
        }
    }

    // ========================
    // 热启动（warm start）
    // ========================

    bool skipBnBSearch = false;

    // If caller provided an external init, use it as the initial upper bound.
    if(useExternalInit)
    {
        optR = externalInitR;
        optT = externalInitT;
        optError = EvaluateEnergyDT(optR, optT);
        if(debug)
        {
            dbg_printf(debug, "[RobustGoICP] external init provided. optError=%.6g\n", (double)optError);
            dbg_printf(debug, "[RobustGoICP] external init Rt: ");
            PrintMatrixRtBrief(optR, optT);
        }
    }

    // If no external init and warm-start disabled, initialize with identity pose.
    if(!useExternalInit && !enableInternalWarmStart)
    {
        optR = Matrix::eye(3);
        optT = Matrix::ones(3, 1) * 0;
        optError = EvaluateEnergyDT(optR, optT);
    }

    if(enableInternalWarmStart)
    {
        // 方案A：直接从单位位姿做一次 PCL ICP（若无 PCL 则退化为单位位姿）
        Matrix R_direct = Matrix::eye(3);
        Matrix t_direct = Matrix::ones(3,1) * 0;
        double icpDirectTime = 0.0;
#ifdef HAVE_PCL
        {
        using PointT = pcl::PointXYZ;
        using CloudT = pcl::PointCloud<PointT>;

        auto model = CloudT::Ptr(new CloudT);
        auto data  = CloudT::Ptr(new CloudT);
        model->reserve(static_cast<size_t>(Nm));
        data->reserve(static_cast<size_t>(Nd));
        for(int i = 0; i < Nm; ++i) model->push_back(PointT(pModel[i].x, pModel[i].y, pModel[i].z));
        for(int i = 0; i < Nd; ++i) data->push_back(PointT(pData[i].x, pData[i].y, pData[i].z));

        pcl::IterativeClosestPoint<PointT, PointT> icp;
        icp.setInputSource(data);
        icp.setInputTarget(model);
        icp.setMaximumIterations(50);
        icp.setMaxCorrespondenceDistance(0.05);
        icp.setTransformationEpsilon(1e-9);
        icp.setEuclideanFitnessEpsilon(1e-8);

        Eigen::Matrix4f T0 = Eigen::Matrix4f::Identity();
        const double t0 = ElapsedSec();
        CloudT aligned;
        icp.align(aligned, T0);
        const double t1 = ElapsedSec();
        icpDirectTime = (t1 - t0);

        if(icp.hasConverged())
        {
            Eigen::Matrix4f T = icp.getFinalTransformation();
            R_direct = Matrix::eye(3);
            t_direct = Matrix::ones(3, 1) * 0;
            R_direct.val[0][0] = T(0,0); R_direct.val[0][1] = T(0,1); R_direct.val[0][2] = T(0,2);
            R_direct.val[1][0] = T(1,0); R_direct.val[1][1] = T(1,1); R_direct.val[1][2] = T(1,2);
            R_direct.val[2][0] = T(2,0); R_direct.val[2][1] = T(2,1); R_direct.val[2][2] = T(2,2);
            t_direct.val[0][0] = T(0,3);
            t_direct.val[1][0] = T(1,3);
            t_direct.val[2][0] = T(2,3);
        }
    }
#endif


        if(debug)
        {
            std::cout << "[RobustGoICP] direct ICP time=" << icpDirectTime << std::endl;
            std::cout << "[RobustGoICP] direct ICP Rotation Matrix:\n" << R_direct << std::endl;
            std::cout << "[RobustGoICP] direct ICP Translation Vector:\n" << t_direct << std::endl;
            const float e_direct_dbg = EvaluateEnergyDT(R_direct, t_direct);
            std::cout << "Error*: " << e_direct_dbg << " (ICP direct)" << std::endl;
        }

    // if(debug)/必须要输出的没必要存在
    // {
    //     dbg_printf(debug, "[RobustGoICP] direct ICP time=%.3fs\n", icpDirectTime);
    //     dbg_printf(debug, "[RobustGoICP] direct ICP Rotation Matrix:\n");
    //     std::cout << R_direct << std::endl;
    //     dbg_printf(debug, "[RobustGoICP] direct ICP Translation Vector:\n");
    //     std::cout << t_direct << std::endl;
    // }

        // 方案B：粗配准 + 一次 ICP refine
        Matrix R0, t0;
        dbg_printf(debug, "[RobustGoICP] warm start: FPFH+RANSAC...\n");
        const double warm_t0 = ElapsedSec();
        RunFPFHRansac(R0, t0);
        const double warm_t1 = ElapsedSec();

        if(debug)
        {
            std::cout << "[RobustGoICP] warm start (coarse) done. time=" << (warm_t1 - warm_t0) << "s" << std::endl;
            std::cout << "[RobustGoICP] coarse Rotation Matrix:\n" << R0 << std::endl;
            std::cout << "[RobustGoICP] coarse Translation Vector:\n" << t0 << std::endl;
            const float e_coarse_dbg = EvaluateEnergyDT(R0, t0);
            std::cout << "Error*: " << e_coarse_dbg << " (FPFH+RANSAC coarse)" << std::endl;
        }

    // If debug is enabled, keep additional tagged prints (optional)
    // if(debug)
    // {
    //     dbg_printf(debug, "[RobustGoICP] warm start (coarse) done. time=%.3fs\n", (warm_t1 - warm_t0));
    //     dbg_printf(debug, "[RobustGoICP] coarse Rotation Matrix:\n");
    //     std::cout << R0 << std::endl;
    //     dbg_printf(debug, "[RobustGoICP] coarse Translation Vector:\n");
    //     std::cout << t0 << std::endl;
    //     const float e_coarse = EvaluateEnergyDT(R0, t0);
    //     dbg_printf(debug, "Error*: %.6g (FPFH+RANSAC coarse)\n", (double)e_coarse);
    // }

        Matrix R1 = R0;
        Matrix t1 = t0;
        double icpWarmTime = 0.0;
#ifdef HAVE_PCL
        {
        using PointT = pcl::PointXYZ;
        using CloudT = pcl::PointCloud<PointT>;

        auto model = CloudT::Ptr(new CloudT);
        auto data  = CloudT::Ptr(new CloudT);
        model->reserve(static_cast<size_t>(Nm));
        data->reserve(static_cast<size_t>(Nd));
        for(int i = 0; i < Nm; ++i) model->push_back(PointT(pModel[i].x, pModel[i].y, pModel[i].z));
        for(int i = 0; i < Nd; ++i) data->push_back(PointT(pData[i].x, pData[i].y, pData[i].z));

        Eigen::Matrix4f T0 = Eigen::Matrix4f::Identity();
        T0(0,0) = R0.val[0][0]; T0(0,1) = R0.val[0][1]; T0(0,2) = R0.val[0][2]; T0(0,3) = t0.val[0][0];
        T0(1,0) = R0.val[1][0]; T0(1,1) = R0.val[1][1]; T0(1,2) = R0.val[1][2]; T0(1,3) = t0.val[1][0];
        T0(2,0) = R0.val[2][0]; T0(2,1) = R0.val[2][1]; T0(2,2) = R0.val[2][2]; T0(2,3) = t0.val[2][0];

        pcl::IterativeClosestPoint<PointT, PointT> icp;
        icp.setInputSource(data);
        icp.setInputTarget(model);
        icp.setMaximumIterations(50);
        icp.setMaxCorrespondenceDistance(0.05);
        icp.setTransformationEpsilon(1e-9);
        icp.setEuclideanFitnessEpsilon(1e-8);

        const double icp_t0 = ElapsedSec();
        CloudT aligned;
        icp.align(aligned, T0);
        const double icp_t1 = ElapsedSec();
        icpWarmTime = (icp_t1 - icp_t0);

        if(icp.hasConverged())
        {
            Eigen::Matrix4f T1 = icp.getFinalTransformation();
            R1 = Matrix::eye(3);
            t1 = Matrix::ones(3, 1) * 0;
            R1.val[0][0] = T1(0,0); R1.val[0][1] = T1(0,1); R1.val[0][2] = T1(0,2);
            R1.val[1][0] = T1(1,0); R1.val[1][1] = T1(1,1); R1.val[1][2] = T1(1,2);
            R1.val[2][0] = T1(2,0); R1.val[2][1] = T1(2,1); R1.val[2][2] = T1(2,2);
            t1.val[0][0] = T1(0,3);
            t1.val[1][0] = T1(1,3);
            t1.val[2][0] = T1(2,3);
        }
    }
#endif

        float e_direct = EvaluateEnergyDT(R_direct, t_direct);
        float e_warm   = EvaluateEnergyDT(R1, t1);

        if(debug)
        {
            dbg_printf(debug, "Error*: %.6g (ICP %.3fs, direct)\n", (double)e_direct, icpDirectTime);
            dbg_printf(debug, "Error*: %.6g (ICP %.3fs, coarse+ICP)\n", (double)e_warm, icpWarmTime);
        }

        // 选更小的作为初始值
        if(e_warm <= e_direct)
        {
            optR = R1;
            optT = t1;
            optError = e_warm;
            if(debug) dbg_printf(debug, "Error*: %.6g (Init, choose coarse+ICP)\n", (double)optError);
        }
        else
        {
            optR = R_direct;
            optT = t_direct;
            optError = e_direct;
            if(debug) dbg_printf(debug, "Error*: %.6g (Init, choose direct ICP)\n", (double)optError);
        }

        if(debug)
        {
            printf("Error*: %.6g (ICP %.3fs)\n", (double)optError,
                   (e_warm <= e_direct) ? icpWarmTime : icpDirectTime);
        }
    }

    // ========================
    // Adaptive BnB trigger: if warm-start is already excellent, skip global search.
    // ========================
    if(enableAdaptiveBnBTrigger && bnbTriggerFitnessThresh > 0.0f && bnbTriggerRmseThresh > 0.0f)
    {
        float initFitness = 0.0f;
        float initInlierRMSE = 1e30f;
        int initInliers = 0;
        ComputeFitnessAndInlierRMSE_DT(optR, optT, bnbTriggerRmseThresh, initFitness, initInlierRMSE, initInliers);

        if((initFitness >= bnbTriggerFitnessThresh) && (initInlierRMSE <= bnbTriggerRmseThresh))
        {
            std::cout << "[RobustGoICP] Warm start quality is excellent. Skipping BnB."
                      << " (fitness=" << initFitness
                      << ", inlier_rmse=" << initInlierRMSE
                      << ", tau=" << bnbTriggerRmseThresh
                      << ", inliers=" << initInliers << "/" << Nd << ")" << std::endl;
            skipBnBSearch = true;
        }
        else
        {
            std::cout << "[RobustGoICP] Warm start quality insufficient. Starting Global BnB Search..."
                      << " (fitness=" << initFitness
                      << ", inlier_rmse=" << initInlierRMSE
                      << ", tau=" << bnbTriggerRmseThresh
                      << ", inliers=" << initInliers << "/" << Nd << ")" << std::endl;
        }
    }

    // current_points: 当前最优(Init)点云（I/O 很重，默认可关）
    if(doSaveArtifacts)
        WriteTransformedPointsTxt(outputDir + std::string("/current_points.txt"), pData, Nd, optR, optT);

    // progress csv/log (match old style more)
    std::ofstream progress_ofs;
    std::ofstream progress_csv;

    auto write_progress = [&](long long it, float lb, const char* tag)
    {
        if(!doSaveArtifacts) return;
        double elapsed = (double)(clock() - clockBegin_) / CLOCKS_PER_SEC;

        if(progress_ofs.is_open())
        {
            progress_ofs << it << ", " << optError << ", " << lb << ", " << elapsed;
            if(tag && tag[0] != 0) progress_ofs << ", " << tag;
            progress_ofs << "\n";
            progress_ofs << "R:\n" << optR << "\n";
            progress_ofs << "T:\n" << optT << "\n";
            progress_ofs.flush();
        }
        if(progress_csv.is_open())
        {
            progress_csv << it << "," << optError << "," << lb << "," << elapsed << "," << nodesPopped << "," << nodesGenerated << "," << nodesPrunedStage1 << "," << stage2TriggerCount << "," << nodesPrunedStage2 << "\n";
            progress_csv.flush();
        }

        // iter_points checkpoint
        if(!iterDir.empty())
        {
            char chkname[512];
            _snprintf(chkname, sizeof(chkname), "%s/checkpoint_%06lld.txt", iterDir.c_str(), it);
            WriteTransformedPointsTxt(std::string(chkname), pData, Nd, optR, optT);
        }

        // also update current_points
        WriteTransformedPointsTxt(outputDir + std::string("/current_points.txt"), pData, Nd, optR, optT);

        // Console printing: match old GoICP exactly (do not depend on debug)
        std::cout << "[Progress] iter=" << it << ", optError=" << optError << ", LB=" << lb << ", time=" << elapsed << "s" << std::endl;
    };

    if(doSaveArtifacts && progressInterval > 0)
    {
        std::string progressLogPath = outputDir + std::string("/") + std::string(progressLogFile);
        progress_ofs.open(progressLogPath.c_str(), std::ios::out);
        if(progress_ofs.is_open())
        {
            progress_ofs << std::fixed << std::setprecision(6);
            // 兼容旧格式：保留前三列解析；多出来的 tag 列不影响只按前三列读的脚本
            progress_ofs << "iter, optError, lowerBound, time(s), tag\n";
        }

        std::string progressCSVPath = outputDir + std::string("/") + std::string("progress_stats.csv");
        progress_csv.open(progressCSVPath.c_str(), std::ios::out);
        if(progress_csv.is_open())
            progress_csv << "iter,optError,lowerBound,elapsed,nodesPopped,nodesGenerated,prunedStage1,stage2Trigger,prunedStage2\n";

        // 确保脚本运行时至少有一条记录（init）
        write_progress(0, initNodeRot.lb, "init");
    }

    std::priority_queue<ROTNODE> queueRot;
    if(!skipBnBSearch)
        queueRot.push(initNodeRot);

    long long iter = 0;

    while(!queueRot.empty())
    {
        if(timeLimitSec > 0 && ElapsedSec() > timeLimitSec)
        {
            dbg_printf(debug, "[RobustGoICP][OuterBnB] TIME LIMIT reached (%.3fs). stop.\n", ElapsedSec());
            break;
        }
        if(maxOuterPops > 0 && nodesPopped >= maxOuterPops)
        {
            dbg_printf(debug, "[RobustGoICP][OuterBnB] maxOuterPops reached (%lld). stop.\n", nodesPopped);
            break;
        }
        
        // ===== Quick Failure Detection: if LB is stuck at 0 for too long, give up =====
        // This catches cases where the registration is fundamentally misaligned
        if(nodesPopped > quickFailurePopThreshold && 
           queueRot.top().lb < quickFailureLBThreshold && 
           (optError - queueRot.top().lb) > quickFailureGapMultiplier * eps)
        {
            std::cout << "[RobustGoICP][OuterBnB] Lower bound STUCK at " << queueRot.top().lb 
                      << " (optError=" << optError << ", gap=" << (optError - queueRot.top().lb) 
                      << " > " << (quickFailureGapMultiplier * eps) << "). Aborting after " << nodesPopped 
                      << " pops (possible fundamental misalignment)." << std::endl;
            dbg_printf(debug, "[RobustGoICP][OuterBnB] Early exit due to stuck LB\n");
            break;
        }

        ROTNODE parent = queueRot.top();
        queueRot.pop();
        nodesPopped++;

        // Epsilon termination (align with old when L2; Welsch uses robustGapThresh)
        // Optionally force a minimum amount of BnB work before allowing convergence.
        if(forceBnBMinPops <= 0 || nodesPopped >= forceBnBMinPops)
        {
            if((optError - parent.lb) <= eps)
            {
                // Always print a one-line converge reason (even if debug=0)
                std::cout << "Error*: " << optError << ", LB: " << parent.lb
                          << ", epsilon: " << eps
                          << (robust_useL2 ? " (L2)" : " (Welsch)")
                          << std::endl;

                dbg_printf(debug,
                    "[RobustGoICP][OuterBnB] Converged: optError=%.6g LB=%.6g eps=%.6g mode=%s\n",
                    (double)optError, (double)parent.lb, (double)eps, robust_useL2 ? "L2" : "Welsch");
                break;
            }
        }

        // old-style progress output (console + file)
        if(progressInterval > 0 && (iter > 0) && (iter % progressInterval == 0))
        {
            write_progress(iter, parent.lb, "interval");
        }

        if(parent.lb >= optError)
        {
            iter++;
            continue;
        }

        // stop splitting rotation if level too deep
        if(parent.l >= maxRotLevel)
        {
            iter++;
            continue;
        }

        ROTNODE node;
        node.w = parent.w / 2.0f;
        node.l = parent.l + 1;

        for(int j = 0; j < 8; ++j)
        {
            node.a = parent.a + (j & 1) * node.w;
            node.b = parent.b + ((j >> 1) & 1) * node.w;
            node.c = parent.c + ((j >> 2) & 1) * node.w;

            // center
            float v1 = node.a + node.w / 2.0f;
            float v2 = node.b + node.w / 2.0f;
            float v3 = node.c + node.w / 2.0f;

            // pi-ball check
            if(std::sqrt(v1 * v1 + v2 * v2 + v3 * v3) - SQRT3 * node.w / 2.0f > PI)
                continue;

            // Rodrigues
            float t = std::sqrt(v1 * v1 + v2 * v2 + v3 * v3);
            float R11, R12, R13, R21, R22, R23, R31, R32, R33;
            if(t > 0)
            {
                float ax = v1 / t, ay = v2 / t, az = v3 / t;
                float ct = std::cos(t);
                float ct2 = 1 - ct;
                float st = std::sin(t);

                float tmp121 = ax * ay * ct2; float tmp122 = az * st;
                float tmp131 = ax * az * ct2; float tmp132 = ay * st;
                float tmp231 = ay * az * ct2; float tmp232 = ax * st;

                R11 = ct + ax * ax * ct2;  R12 = tmp121 - tmp122;    R13 = tmp131 + tmp132;
                R21 = tmp121 + tmp122;     R22 = ct + ay * ay * ct2; R23 = tmp231 - tmp232;
                R31 = tmp131 - tmp132;     R32 = tmp231 + tmp232;    R33 = ct + az * az * ct2;

                for(int i = 0; i < Nd; ++i)
                {
                    const POINT3D& p = pData[i];
                    pDataTemp_[i].x = R11 * p.x + R12 * p.y + R13 * p.z;
                    pDataTemp_[i].y = R21 * p.x + R22 * p.y + R23 * p.z;
                    pDataTemp_[i].z = R31 * p.x + R32 * p.y + R33 * p.z;
                }
            }
            else
            {
                std::memcpy(pDataTemp_, pData, sizeof(POINT3D) * Nd);
                R11 = 1; R12 = 0; R13 = 0;
                R21 = 0; R22 = 1; R23 = 0;
                R31 = 0; R32 = 0; R33 = 1;
            }

            // UB: inner translation bnb (rotation known)
            TRANSNODE bestTrans;
            float ub = InnerBnB(node, maxRotDis_[node.l], &bestTrans);

            if(ub < optError)
            {
                optError = ub;
                optR.val[0][0] = R11; optR.val[0][1] = R12; optR.val[0][2] = R13;
                optR.val[1][0] = R21; optR.val[1][1] = R22; optR.val[1][2] = R23;
                optR.val[2][0] = R31; optR.val[2][1] = R32; optR.val[2][2] = R33;
                optT.val[0][0] = bestTrans.x + bestTrans.w / 2.0f;
                optT.val[1][0] = bestTrans.y + bestTrans.w / 2.0f;
                optT.val[2][0] = bestTrans.z + bestTrans.w / 2.0f;

                // 确保 optError 改善时立刻落盘（脚本更容易观察到中间过程）
                if(progressInterval > 0)
                    write_progress(iter, parent.lb, "improve");

                // ===== Dynamic Queue Pruning (Eager Deletion) =====
                {
                    std::priority_queue<ROTNODE> queueRotNew;
                    while(!queueRot.empty())
                    {
                        ROTNODE qn = queueRot.top();
                        queueRot.pop();
                        if(qn.lb < optError)
                            queueRotNew.push(qn);
                        else
                            nodesPrunedByCleanup++;
                    }
                    queueRot.swap(queueRotNew);
                }
            }

            // === LB: cascaded pruning (Stage1 DT + optional Stage2 spherical-cap) ===
            float lb = 0.0f;
            {
                bool pruned = false;
                const float lb1 = LowerBoundStage1_DT(node, initNodeTrans, optError, pruned);
                if(pruned)
                {
                    nodesPrunedStage1++;
                    continue;
                }

                lb = lb1;

                // Stage2 is optional and risky if not a strict lower bound.
                // Only apply when explicitly enabled AND translation domain is small enough.
                if(enableOuterStage2LB && initNodeTrans.w <= outerStage2EnableTransW)
                {
                    stage2TriggerCount++;
                    const float lb2 = LowerBoundStage2_SphericalCap(node, initNodeTrans);
                    if(lb2 > optError)
                    {
                        nodesPrunedStage2++;
                        continue;
                    }
                    if(lb2 > lb) lb = lb2;
                }

                if(debug && debugEveryOuterIter > 0 && (iter % debugEveryOuterIter == 0))
                {
                    dbg_printf(debug,
                        "[RobustGoICP][OuterBnB] child rotL=%d ub=%.6g lb=%.6g (tBoxW=%.6g stage2Outer=%d)\n",
                        node.l, (double)ub, (double)lb, (double)initNodeTrans.w, (int)(enableOuterStage2LB && initNodeTrans.w <= outerStage2EnableTransW));
                }
            }

            node.ub = ub;
            node.lb = lb;
            queueRot.push(node);
            nodesGenerated++;
        }

        iter++;
    }

    // 结束时至少写一次最终记录（即便 iter < progressInterval）
    if(doSaveArtifacts && progressInterval > 0)
        write_progress(iter, 0.0f, "final");

    // close logs
    if(progress_ofs.is_open()) progress_ofs.close();
    if(progress_csv.is_open()) progress_csv.close();

    // final outputs
    if(doSaveArtifacts)
        WriteTransformedPointsTxt(outputDir + std::string("/checkpoint_final.txt"), pData, Nd, optR, optT);

    if(saveFinalTransform && !outputDir.empty())
    {
        char fname[512];
        _snprintf(fname, sizeof(fname), "%s/final_transform.txt", outputDir.c_str());
        std::ofstream tofs(fname, std::ios::out);
        if(tofs.is_open())
        {
            tofs << std::fixed << std::setprecision(6);
            tofs << "Rotation:\n" << optR << "\n";
            tofs << "Translation:\n" << optT << "\n";
            tofs.close();
        }
    }

    return optError;
}

float RobustGoICP::Register()
{
    clockBegin_ = clock();
    Initialize();

    dtQueryCount = 0;
    ubImproveCount = 0;

    dbg_printf(debug, "[RobustGoICP] Register() begin: Nm=%d Nd=%d doTrim=%d inlierNum=%d\n", Nm, Nd, (int)doTrim, inlierNum_);
    dbg_printf(debug, "[RobustGoICP] params: welschSigma=%.6g initRotW=%.6g initTransW=%.6g\n",
               (double)welschSigma, (double)initNodeRot.w, (double)initNodeTrans.w);

    OuterBnB();

    dbg_printf(debug, "[RobustGoICP] stats: dtQueryCount=%lld ubImproveCount=%lld\n", dtQueryCount, ubImproveCount);

    Clear();
    dbg_printf(debug, "[RobustGoICP] Register() end: optError=%.6g elapsed=%.3fs\n", (double)optError, ElapsedSec());
    return optError;
}
