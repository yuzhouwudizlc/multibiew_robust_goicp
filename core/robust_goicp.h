#pragma once

// RobustGoICP: non-destructive parallel implementation for comparative benchmarking.
// - Keeps original GoICP unchanged.
// - Implements Welsch objective + cascaded lower bounding (DT fast prune + KDTree spherical-cap bound).
//
// ========================
// 中文说明（阅读指南）
// ========================
// 这个类是“对比实验用”的新算法实现：
// 1) 目标函数（energy）使用 Welsch 鲁棒损失，而不是原 GoICP 的平方误差 SSE。
// 2) 搜索框架仍是 GoICP 的双层 Branch-and-Bound：
//    - OuterBnB：在旋转空间做 BnB
//    - InnerBnB：在平移空间做 BnB（给定旋转）
// 3) 为了加速剪枝，采用级联下界：
//    - Stage1：DT（Distance Transform）快速松下界，用于大量剪枝
//    - Stage2：KDTree + 球冠几何公式的“更紧下界”，只在平移 cell 足够小时启用
// 4) 为避免“卡死/极慢”，提供 timeLimit/maxPops 等硬预算。
//
// 注意：这里 Stage2 的球冠 bound 在实现上更偏启发式，未必严格可证为下界。
// 因此默认禁用 OuterBnB 中的 Stage2（enableOuterStage2LB=false），避免误剪枝导致外层队列过早为空。

#include <string>
#include <queue>
#include <vector>
#include <cmath>
#include <ctime>

#include "jly_goicp.h"
#include "jly_sorting.hpp"
#include "nanoflann.hpp"

#define PI 3.1415926536
#define SQRT3 1.732050808

class RobustGoICP
{
public:
    // --- input point sets (same layout as GoICP)
    int Nm = 0;
    int Nd = 0;
    POINT3D* pModel = nullptr;
    POINT3D* pData  = nullptr;

    // --- configuration (mirrors GoICP)
    ROTNODE  initNodeRot;
    TRANSNODE initNodeTrans;

    DT3D dt;

    float MSEThresh = 0.0f; // 兼容字段：RobustGoICP 的能量不是 MSE/SSE，但保留以便复用配置系统

    // ===== new-only epsilon for Welsch objective =====
    // When robust_useL2=0 (Welsch), energy is in [0, N] roughly, so MSEThresh*N is not a meaningful gap threshold.
    // Use this absolute gap threshold instead for epsilon termination: stop when (optError - LB) <= robustGapThresh.
    // Set <=0 to fall back to legacy behavior (MSEThresh * inlierNum).
    float robustGapThresh = 0.0f;

    float trimFraction = 0.0f;
    bool  doTrim = false;      // 是否做 trimming（只取部分 inliers）。Robust 目前能量实现里对 trim 支持有限。

    // --- robust params
    // Welsch 损失的尺度参数 sigma：
    //   loss(d^2) = 1 - exp(- d^2 / (2*sigma^2))
    // sigma 越小 -> 更“强鲁棒”（大残差更快饱和），但不同位姿的能量差异也可能变小（不利于搜索）。
    float welschSigma = 1.0f;

    // --- outputs
    // robust energy：所有点(或 inliers)的 Welsch loss 求和，越小越好
    float optError = 0.0f;
    Matrix optR;
    Matrix optT;

    // directory to write artifacts
    std::string outputDir = "demo";

    // artifact writing switches
    // - When false: do NOT write checkpoint_*.txt/current_points.txt/progress logs (major speedup on Windows).
    // - Keep default=true to preserve existing behavior.
    bool saveIntermediateResults = true;
    // Write final_transform.txt (small). Typically keep consistent with saveIntermediateResults.
    bool saveFinalTransform = true;

    // progress logging
    int progressInterval = 20;
    const char* progressLogFile = "progress_log.txt";

    // per-run counters for benchmarking
    long long nodesPopped = 0;        // OuterBnB 弹出的旋转节点数
    long long nodesGenerated = 0;     // 生成的节点数（rot+trans 混用统计）
    long long nodesPrunedStage1 = 0;  // Stage1(DT) 剪枝次数
    long long nodesPrunedStage2 = 0;  // Stage2(KDTree) 剪枝次数
    long long stage2TriggerCount = 0; // Stage2 被调用的次数
    long long nodesPrunedByCleanup = 0; // OuterBnB: optError 改善后队列清扫剪枝次数

    // ===== Stage-2 trigger tuning =====
    // Only run the expensive KDTree+spherical-cap bound when Stage1 LB is already close to bestT.
    // Condition (in InnerBnB): bestT - LB1 < stage2MarginAbs(bestT)
    // - If stage2MarginIsRatio=true: stage2Margin = ratio in [0,1], interpreted as stage2Margin * bestT.
    // - Else: stage2Margin is an absolute margin in the same units as the objective.
    float stage2Margin = 0.05f;          // default: 5% of bestT
    bool  stage2MarginIsRatio = true;
    int   maxStage2PerInner = 50;        // per InnerBnB() call budget

    // ===== Stage-2 profiling stats =====
    long long stage2SkippedByLB = 0;     // skipped because LB1 already prunes
    long long stage2SkippedByMargin = 0; // skipped because bestT-LB1 is not small enough
    long long stage2SkippedByBudget = 0; // skipped due to per-call budget
    long long stage2EarlyExitCount = 0;  // Stage2 sum early-exit when already > bestT

    // placeholder S4PCS
    bool useS4PCSStub = true; // 是否使用 PCL 粗配准（FPFH+RANSAC）作为热启动

    // ===== warm-start control =====
    // When false, skip internal warm-start (direct ICP / FPFH+RANSAC) entirely.
    // Useful when the caller already provides an initialization.
    bool enableInternalWarmStart = true;

    // Optional: external initialization (typically from a higher-level warm-start).
    // If useExternalInit=true, RobustGoICP will initialize optR/optT/optError from it
    // before BnB starts.
    bool useExternalInit = false;
    Matrix externalInitR;
    Matrix externalInitT;

    // ===== debugging / budgets =====
    bool debug = true;
    int debugEveryOuterIter = 1;      // OuterBnB 每隔多少次打印一次
    int debugEveryInnerPops = 20000;  // InnerBnB 每弹出多少次打印一次

    // hard budgets to avoid "stuck" runs
    double timeLimitSec = 2.0;      // 时间上限（秒），0 表示不限制
    long long maxOuterPops = 20; // OuterBnB 最大 pop 数，0 表示不限制
    long long maxInnerPops = 20; // InnerBnB 每次调用的最大 pop 数，0 表示不限制
    int maxRotLevel = MAXROTLEVEL - 1; // 旋转细分最大层数（到达则不再细分）
    float minTransWidth = 1e-3f;       // 平移 cell 的最小边长（<= 则不再细分）

    // ===== Quick Failure Detection (快速失败检测参数) =====
    // 当 BnB 搜索陷入困境（下界无法改善）时，快速退出而不是永远卡住
    long long quickFailurePopThreshold = 10000;    // pop 数超过此值时检查是否应快速失败
    float quickFailureLBThreshold = 1.0f;          // 下界小于此值表示计算失败
    float quickFailureGapMultiplier = 2.0f;        // gap > gap_multiplier * epsilon 时快速失败

    // runtime counters
    long long innerPops = 0;           // InnerBnB 全局 pop 计数（跨多次调用累计）

    // ===== translation search domain (Robust-only, does not affect old GoICP) =====
    // 由于全局平移搜索盒太大时会极慢，这里支持围绕“热启动平移”自动设置 initNodeTrans：
    // - autoCenterTransBox=true：根据 model/data bbox extents 给出一个宽度，并以热启动 t0 为中心
    // - transBoxHalfWidthFixed>0：强制使用固定半宽度（更激进地缩小搜索域）
    bool autoCenterTransBox = true;
    float transBoxScale = 1.5f;     // initNodeTrans.w = transBoxScale * max(bbox extent)
    float transBoxMinW = 0.5f;      // clamp 最小宽度
    float transBoxMaxW = 5.0f;      // clamp 最大宽度

    // 如果 >0，覆盖 autoCenter 的宽度：initNodeTrans.w = 2 * transBoxHalfWidthFixed
    float transBoxHalfWidthFixed = 0.0f;

    // ===== Stage-2 trigger =====
    // Stage2（KDTree+球冠）只在平移 cell 足够小的时候启用，避免根节点就跑大量 KDTree 查询。
    float stage2EnableTransW = 0.001f;

    // OuterBnB 是否使用 Stage2 来做“旋转节点界”的剪枝。
    // 由于 Stage2 在实现上偏启发式，默认关闭，避免误剪枝导致外层队列过早为空。
    bool enableOuterStage2LB = false;

    // 如果 outer stage2 启用，仅当 initNodeTrans.w <= outerStage2EnableTransW 才会运行 outer-stage2。
    float outerStage2EnableTransW = 0.001f;

    // ===== performance =====
    // 在计算 UB/LB 的求和时，如果部分和已经超过当前 best，就提前退出（减少 DT 查询）。
    bool earlyExitOnBest = true;

    // ===== extra stats for profiling =====
    long long dtQueryCount = 0;     // 调用 dt.Distance() 的次数（越大越慢）
    long long ubImproveCount = 0;   // UB 被刷新（变小）的次数

    // ===== objective switch (for paper comparison) =====
    // 1: 使用 L2 SSE（sum d^2），与 old GoICP 的 Error* 量纲一致，便于直接对比
    // 0: 使用 Welsch 鲁棒目标（sum (1-exp(-d^2/(2*sigma^2))))）
    // 默认先用 L2，后续论文/实验需要鲁棒时在 config 里设 robust_useL2=0。
    bool robust_useL2 = true;

    // ===== unified evaluation metrics config =====
    // overlap threshold tau = bbox_diag * overlapTauRatio
    float overlapTauRatio = 0.01f;
    bool  clampOverlapTau = false;
    float overlapTauMin = 0.0f;
    float overlapTauMax = 1e9f;

    // evaluate overlap/inliers with k=trimmed count derived from final pose
    // - if useEstimatedTrimForEval=true: k = (#pairs with dist<=tau)
    // - else: use configured trim (doTrim/trimFraction)
    bool useEstimatedTrimForEval = true;

    struct EvalMetrics
    {
        int N = 0;
        float bboxDiag = 0.0f;
        float tau = 0.0f;

        int inlierK = 0;
        float inlierRatio = 0.0f;

        double sse = 0.0;
        double mse = 0.0;
        double rmse = 0.0;

        double trimmedSSE = 0.0;
        double trimmedMSE = 0.0;
        double trimmedRMSE = 0.0;

        double inlierSSE = 0.0;   // SSE over inliers defined by tau
        double inlierMSE = 0.0;
        double inlierRMSE = 0.0;
    };

    // Evaluate metrics using DT distances under (R,t). This does not modify optR/optT.
    // If dtPtr is null, returns zeros.
    static EvalMetrics EvaluateMetricsDT(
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
        bool useEstimatedTrimForEval);

    // ===== control switches =====
    // Force RobustGoICP to run at least this many OuterBnB pops before allowing epsilon termination.
    // Useful when warm-start makes optError very small and OuterBnB exits immediately.
    long long forceBnBMinPops = 0;

    // ===== Adaptive BnB trigger (skip global search when warm-start is excellent) =====
    // If enabled, after warm-start initializes optR/optT, RobustGoICP will evaluate a cheap
    // fitness/RMSE (DT-based) and may skip the expensive global BnB.
    bool  enableAdaptiveBnBTrigger = true;
    float bnbTriggerFitnessThresh = 0.8f;
    float bnbTriggerRmseThresh = 0.01f;

    RobustGoICP();

    void BuildDT();
    float Register();

private:
    void ComputeFitnessAndInlierRMSE_DT(
        const Matrix& R,
        const Matrix& t,
        float inlierTau,
        float& outFitness,
        float& outInlierRMSE,
        int& outInliers);

    // ===== KDTree (for Stage-2) =====
    // nanoflann 需要一个“数据集接口”，这里用三个数组存 model 点云。
    struct ModelCloud
    {
        std::vector<float> x, y, z;

        inline size_t kdtree_get_point_count() const { return x.size(); }

        inline float kdtree_get_pt(const size_t idx, int dim) const
        {
            if (dim == 0) return x[idx];
            if (dim == 1) return y[idx];
            return z[idx];
        }

        // 计算 query 点到云中第 idx_p2 个点的“平方距离”（nanoflann 要求）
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
        nanoflann::L2_Simple_Adaptor<float, ModelCloud>,
        ModelCloud,
        3
    > KDTree;

    ModelCloud modelCloud_;
    KDTree* kdtree_ = nullptr;

    // ===== temp buffers =====
    float* normData_ = nullptr;     // 每个 data 点到原点的范数 ||x_i||，用于计算 maxRotDis
    float* minDis_ = nullptr;       // 暂存 DT 距离（用于 trim/select 和能量计算）
    float** maxRotDis_ = nullptr;   // 每一层旋转细分下每个点的最大旋转位移半径
    POINT3D* pDataTemp_ = nullptr;  // 当前旋转节点下：把原始 data 旋转后的点（不含平移）

    int inlierNum_ = 0;

    // ===== internal state =====
    clock_t clockBegin_ = 0;

    // ===== helpers =====
    void Initialize();
    void Clear();

    // Welsch loss：输入 d^2（距离平方）
    inline float WelschLossFromD2(float d2) const
    {
        const float inv = 1.0f / (2.0f * welschSigma * welschSigma);
        return 1.0f - std::exp(-d2 * inv);
    }

    // Stage1：使用 DT 的松下界（计算非常快），并可 early-exit。
    float LowerBoundStage1_DT(const ROTNODE& nodeRot, const TRANSNODE& nodeTrans, float currentBest, bool& pruned);

    // Stage2：KDTree + 球冠几何公式（更紧但更慢），只在 trans cell 小时启用。
    float LowerBoundStage2_SphericalCap(const ROTNODE& nodeRot, const TRANSNODE& nodeTrans);

    // Inner translation BnB：给定 rotNode 对平移空间做 BnB
    float InnerBnB(const ROTNODE& rotNode, float* maxRotDisL, TRANSNODE* nodeTransOut);

    // Outer rotation BnB：对旋转空间做 BnB，并在每个 rot 子节点调用 InnerBnB
    float OuterBnB();

    void BuildKDTree();

    // PCL 粗配准（FPFH+RANSAC）+ ICP refine
    void RunFPFHRansac(Matrix& R, Matrix& t);

    // 用 DT 评价某个位姿的 robust 能量（用于日志与热启动质量评估）
    float EvaluateEnergyDT(const Matrix& R_eval, const Matrix& t_eval);

    inline double ElapsedSec() const
    {
        return (clockBegin_ == 0) ? 0.0 : (double)(clock() - clockBegin_) / CLOCKS_PER_SEC;
    }

    void DebugPrintHeaderOnce();
    void DebugPrintState(const char* tag) const;
};
