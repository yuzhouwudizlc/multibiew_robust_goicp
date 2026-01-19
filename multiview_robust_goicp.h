#pragma once
/**
 * @file multiview_robust_goicp.h
 * @brief 多视角点云配准 - 基于 RobustGoICP 的全局最优成对配准
 * 
 * 创新点：
 * 1. 使用 RobustGoICP 作为成对配准核心（全局最优 + Welsch鲁棒损失）
 * 2. 累积配准策略：每个新视角配准到已合并的参考点云
 * 3. 位姿图优化（可选）：消除累积漂移
 * 4. 质量评估与噪点过滤
 */

#include <string>
#include <vector>
#include <cmath>

#include "core/matrix.h"
#include "core/jly_goicp.h"
#include "core/robust_goicp.h"

// POINT3D 已在 jly_goicp.h 中定义

/**
 * @brief 目标函数类型枚举
 */
enum class ObjectiveType
{
    L2 = 0,           // 标准 L2 SSE: ∑d²
    Welsch = 1,       // Welsch 鲁棒损失: ∑(1 - e^(-d²/2σ²))
    TruncatedL2 = 2   // 截断 L2: ∑min(d²/β², c̄²)
};

/**
 * @brief 预处理信息（用于逆变换恢复原始坐标）
 */
struct PreprocessInfo
{
    bool applied = false;
    float centroidModel[3] = {0, 0, 0};  // Model质心
    float centroidData[3] = {0, 0, 0};   // Data质心
    float scaleModel = 1.0f;             // Model缩放因子
    float scaleData = 1.0f;              // Data缩放因子
    float jointScale = 1.0f;             // 联合缩放因子
};

/**
 * @brief 热启动方法结果
 */
struct WarmStartResult
{
    std::string methodName;
    Matrix R;                 // 旋转矩阵
    Matrix T;                 // 平移向量
    float error = 1e30f;      // 配准误差
    double timeSeconds = 0.0; // 耗时
    bool valid = false;
    
    WarmStartResult() : R(Matrix::eye(3)), T(Matrix::ones(3,1)*0) {}
};

/**
 * @brief 单个视角的配准结果
 */
struct ViewTransform
{
    int viewIndex = -1;           // 视角编号
    Matrix R;                      // 3x3 旋转矩阵 (归一化空间)
    Matrix t;                      // 3x1 平移向量 (归一化空间)
    Matrix R_original;             // 3x3 旋转矩阵 (原始坐标系)
    Matrix t_original;             // 3x1 平移向量 (原始坐标系)
    float error = 0.0f;           // 配准误差
    float fitness = 0.0f;         // 配准质量 (0~1)
    double timeSeconds = 0.0;     // 配准耗时
    bool valid = false;           // 是否有效
    std::string bestWarmStartMethod;  // 最佳热启动方法名称
    
    ViewTransform() : R(Matrix::eye(3)), t(Matrix::ones(3,1)*0),
                      R_original(Matrix::eye(3)), t_original(Matrix::ones(3,1)*0) {}
};

/**
 * @brief 配准质量指标
 */
struct RegistrationMetrics
{
    int totalViews = 0;
    int validViews = 0;
    float avgError = 0.0f;
    float avgFitness = 0.0f;
    float avgOverlap = 0.0f;
    float avgRMSE = 0.0f;
    double totalTime = 0.0;
    float qualityScore = 0.0f;    // 0~100
};

/**
 * @brief 多视角配准配置
 */
struct MultiviewConfig
{
    // === RobustGoICP 配置 ===
    float MSEThresh = 0.001f;
    float welschSigma = 1.0f;
    bool robust_useL2 = true;     // true=L2, false=Welsch (兼容旧配置)
    float trimFraction = 0.0f;
    
    // === 目标函数配置 ===
    ObjectiveType objectiveType = ObjectiveType::L2;  // 0=L2, 1=Welsch, 2=TruncatedL2
    float truncatedL2_beta = 0.1f;    // β: 截断L2的距离阈值（原始空间尺度）
    float truncatedL2_cbar = 1.0f;    // c̄: 截断上限（无量纲）
    
    // === 预处理配置 ===
    bool enablePreprocessing = true;        // 是否启用预处理（归一化）
    float normalizeTargetScale = 1.0f;      // 归一化目标尺度
    
    // === 混合热启动配置 ===
    bool enableHybridWarmStart = true;      // 是否启用混合热启动
    int warmStartMethods = 15;              // 位掩码: 1=FPFH+RANSAC+ICP, 2=DirectICP, 4=NDT+ICP, 8=GICP
    float warmStartTransBoxRatio = 0.3f;    // 热启动后平移搜索范围收缩比例
    float warmStartTransBoxMin = 0.2f;      // 热启动后平移搜索范围最小值

    // 是否启用 BnB 全局搜索（0=只跑 warm-start 立即出结果；1=完整 RobustGoICP BnB）
    bool enableBnB = true;

    // 自适应触发：warm-start 足够好时跳过 BnB
    bool enableAdaptiveBnBTrigger = true;
    float bnbTriggerFitnessThresh = 0.8f;
    float bnbTriggerRmseThresh = 0.01f;
    
    // === 搜索空间 ===
    float rotWidth = 2 * 3.1415926536f;  // 旋转搜索宽度
    float transWidth = 1.0f;              // 平移搜索宽度
    
    // === 预算控制 ===
    double timeLimitSec = 5.0;
    long long maxOuterPops = 50;
    long long maxInnerPops = 50;
    
    // === 快速失败检测参数 ===
    long long quickFailurePopThreshold = 10000;      // pop 数超过此值时检查
    float quickFailureLBThreshold = 1.0f;            // 下界小于此值表示计算失败
    float quickFailureGapMultiplier = 2.0f;          // gap > multiplier * eps 时快速失败
    
    // === DT配置 ===
    int dtSize = 300;
    float dtExpandFactor = 2.0f;
    
    // === 多视角策略 ===
    bool useAccumulatedReference = true;  // 使用累积参考点云
    float accumulateVoxelSize = 0.01f;    // 累积点云下采样
    float minFitnessThreshold = 0.3f;     // 最小配准质量阈值
    float maxRotationDegrees = 120.0f;    // 最大允许旋转角度
    bool skipBadRegistration = true;       // 跳过质量差的配准
    
    // === 失败恢复策略（借鉴 Open3D 多策略方案）===
    float retryFitnessThreshold = 0.5f;   // 低于此阈值触发多策略重试
    float accumulateMinFitness = 0.4f;    // 低于此阈值不加入累积云（防止错误传播）
    float accumulateMaxAngle = 90.0f;     // 超过此角度不加入累积云
    bool enablePrevFrameFallback = true;  // 启用"配准到前一帧"策略
    
    // === 后端优化（Pose Graph Optimization）===
    bool enablePoseGraphOptimization = true;  // 启用后端全局优化
    int pgoMaxIterations = 100;               // PGO 最大迭代次数
    float pgoConvergenceThreshold = 1e-6f;    // PGO 收敛阈值
    
    // === Fitness 指标对齐（与 Open3D 一致）===
    float fitnessTauMultiplier = 2.5f;        // tau = voxel_size * multiplier（与 test.py 一致）
    float fitnessVoxelSize = 0.01f;           // 用于计算 tau 的体素大小
    
    // === 预处理边界裕量（防止点被切掉）===
    float preprocessScaleMargin = 1.1f;       // 归一化时的尺度裕量（1.1 = 10% 边界）
    
    // === 多种子方向性 BnB ===
    bool enableMultiSeedBnB = true;           // 启用多种子 BnB
    float multiSeedRotWidth = 0.5f;           // 每个种子的旋转搜索宽度（弧度）
    
    // === 输出控制 ===
    std::string outputDir = "multiview_output";
    bool saveIntermediateResults = true;
    // 逐步输出合并结果（用于检查 0-1、0-1-2...）
    bool saveStepMergedCloud = false;
    // 逐步合并云的体素下采样（原始坐标系）；0 表示不下采样
    float stepMergedVoxelSize = 0.0f;

    // 最终合并云输出控制（原始坐标系）
    // - 注意：RemoveStatisticalOutliers 在边界/稀疏区域很容易误删点，导致“边缘被切成弧形”。
    float finalMergedVoxelSize = 0.01f;
    bool finalMergedRemoveOutliers = false;
    int finalOutlierNbNeighbors = 20;
    float finalOutlierStdRatio = 2.0f;

    // 调试：保存每个 view 变换到原始坐标系后的点云（不下采样、不滤波）
    // 用于判断“圆角”到底来自删点/下采样，还是来自位姿误差叠加。
    bool saveTransformedViewClouds = false;
    bool verbose = true;
};

/**
 * @brief 多视角点云配准类
 * 
 * 使用方法：
 * 1. 创建实例并设置配置
 * 2. 调用 LoadPointClouds() 加载所有视角
 * 3. 调用 RegisterAll() 执行配准
 * 4. 调用 GetMergedCloud() 获取合并结果
 */
class MultiviewRobustGoICP
{
public:
    MultiviewRobustGoICP();
    ~MultiviewRobustGoICP();
    
    /**
     * @brief 设置配置
     */
    void SetConfig(const MultiviewConfig& config);

    /**
     * @brief 获取当前配置（拷贝）
     * 用于在 LoadConfigFromFile() 后叠加命令行覆盖项。
     */
    MultiviewConfig GetConfig() const { return config_; }
    
    /**
     * @brief 从配置文件加载
     */
    bool LoadConfigFromFile(const std::string& configPath);
    
    /**
     * @brief 加载单个点云文件 (txt格式: N\n x y z\n ...)
     * @return 视角索引，失败返回-1
     */
    int LoadPointCloud(const std::string& filepath);
    
    /**
     * @brief 批量加载点云 (支持通配符模式)
     * @param folder 文件夹路径
     * @param pattern 文件名模式，如 "3D_pcd%d.txt"
     * @param startIdx 起始索引
     * @param endIdx 结束索引
     */
    int LoadPointClouds(const std::string& folder, 
                        const std::string& pattern,
                        int startIdx, int endIdx);
    
    /**
     * @brief 执行多视角配准
     * @param referenceIdx 参考视角索引（默认0）
     * @return 成功配准的视角数
     */
    int RegisterAll(int referenceIdx = 0);
    
    /**
     * @brief 获取指定视角的变换
     */
    const ViewTransform& GetTransform(int viewIdx) const;
    
    /**
     * @brief 获取所有变换
     */
    const std::vector<ViewTransform>& GetAllTransforms() const;
    
    /**
     * @brief 获取配准质量指标
     */
    RegistrationMetrics EvaluateQuality() const;
    
    /**
     * @brief 获取合并后的点云
     * @param voxelSize 下采样体素大小（0表示不下采样）
     * @param removeOutliers 是否移除离群点
     */
    void GetMergedCloud(std::vector<POINT3D>& mergedPoints,
                        float voxelSize = 0.0f,
                        bool removeOutliers = true) const;
    
    /**
     * @brief 保存合并点云到文件
     */
    bool SaveMergedCloud(const std::string& filepath,
                         float voxelSize = 0.0f,
                         bool removeOutliers = true) const;
    
    /**
     * @brief 保存所有变换矩阵
     */
    bool SaveTransforms(const std::string& filepath) const;
    
    /**
     * @brief 保存质量报告
     */
    bool SaveQualityReport(const std::string& filepath) const;
    
    /**
     * @brief 获取视角数量
     */
    int GetNumViews() const { return (int)pointClouds_.size(); }
    
    /**
     * @brief 清空所有数据
     */
    void Clear();

private:
    // === 内部数据 ===
    MultiviewConfig config_;
    std::vector<std::vector<POINT3D>> pointClouds_;      // 各视角点云（原始）
    std::vector<std::vector<POINT3D>> normalizedClouds_; // 各视角点云（归一化后）
    std::vector<ViewTransform> transforms_;               // 各视角变换
    
    // === 预处理信息 ===
    std::vector<PreprocessInfo> preprocessInfos_;  // 每个视角的预处理信息（全局预处理时全部相同）
    PreprocessInfo globalPreprocessInfo_;           // 全局预处理信息（所有view共享）
    
    // === 累积参考点云 ===
    std::vector<POINT3D> accumulatedCloud_;
    PreprocessInfo accumulatedPreprocessInfo_;      // 累积点云的预处理信息
    
    // === 热启动结果 ===
    std::vector<WarmStartResult> lastWarmStartResults_;  // 最近一次热启动的所有结果
    
    // === 内部方法 ===
    
    /**
     * @brief 成对配准：source -> target
     */
    ViewTransform PairwiseRegister(const std::vector<POINT3D>& source,
                                   const std::vector<POINT3D>& target,
                                   int sourceIdx,
                                   const PreprocessInfo* srcPreInfo = nullptr,
                                   const PreprocessInfo* tgtPreInfo = nullptr);
    
    /**
     * @brief 检查变换是否合理
     */
    bool IsTransformValid(const ViewTransform& tf) const;
    
    /**
     * @brief 尝试多种初始化修复失败的配准
     */
    ViewTransform TryAlternativeRegistration(const std::vector<POINT3D>& source,
                                            const std::vector<POINT3D>& target,
                                            int sourceIdx,
                                            const PreprocessInfo* srcInfo = nullptr,
                                            const PreprocessInfo* tgtInfo = nullptr);
    
    /**
     * @brief 后端优化：Pose Graph Optimization
     * 基于 Gauss-Newton/LM 优化所有位姿，最小化相邻帧间的配准误差
     */
    void RunPoseGraphOptimization();
    
    /**
     * @brief 多种子方向性 BnB
     * 用多个离散旋转种子（0, ±45°, ±90°）分别执行约束BnB，选择最优
     */
    ViewTransform RunMultiSeedBnB(const std::vector<POINT3D>& source,
                                  const std::vector<POINT3D>& target,
                                  int sourceIdx,
                                  const Matrix& initR,
                                  const Matrix& initT);
    
    // ============================================
    // 预处理与逆变换
    // ============================================
    
    /**
     * @brief 预处理点云（中心化+归一化）
     * @param points 输入/输出点云
     * @param info 输出预处理信息（用于后续逆变换）
     */
    void PreprocessPointCloud(std::vector<POINT3D>& points, PreprocessInfo& info);
    
    /**
     * @brief 将归一化空间下的变换转换回原始坐标系
     * @param R_norm 归一化空间旋转
     * @param t_norm 归一化空间平移
     * @param srcInfo source点云预处理信息
     * @param tgtInfo target点云预处理信息
     * @param R_orig 输出：原始坐标系旋转
     * @param t_orig 输出：原始坐标系平移
     */
    void ConvertToOriginalCoordinates(const Matrix& R_norm, const Matrix& t_norm,
                                      const PreprocessInfo& srcInfo, const PreprocessInfo& tgtInfo,
                                      Matrix& R_orig, Matrix& t_orig);
    
    // ============================================
    // 混合热启动方法
    // ============================================
    
    /**
     * @brief 混合热启动：执行所有启用的方法并选择最优
     */
    WarmStartResult RunHybridWarmStart(const std::vector<POINT3D>& source,
                                       const std::vector<POINT3D>& target);
    
    /**
     * @brief FPFH + RANSAC + ICP 粗配准
     */
    WarmStartResult RunFPFH_RANSAC_ICP(const std::vector<POINT3D>& source,
                                        const std::vector<POINT3D>& target);
    
    /**
     * @brief 直接ICP（从单位矩阵开始）
     */
    WarmStartResult RunDirectICP(const std::vector<POINT3D>& source,
                                  const std::vector<POINT3D>& target);
    
    /**
     * @brief NDT + ICP（多分辨率）
     */
    WarmStartResult RunNDT_ICP(const std::vector<POINT3D>& source,
                                const std::vector<POINT3D>& target);
    
    /**
     * @brief Generalized ICP
     */
    WarmStartResult RunGICP(const std::vector<POINT3D>& source,
                            const std::vector<POINT3D>& target);
    
    // ============================================
    // 目标函数计算
    // ============================================
    
    /**
     * @brief 计算单点损失（根据 objectiveType）
     * @param dist2 距离的平方 d²
     * @return 损失值
     */
    float ComputePointLoss(float dist2) const;
    
    /**
     * @brief 计算总能量/误差
     */
    float ComputeTotalEnergy(const std::vector<POINT3D>& source,
                             const std::vector<POINT3D>& target,
                             const Matrix& R, const Matrix& t) const;
    
    /**
     * @brief 更新累积参考点云
     */
    void UpdateAccumulatedCloud(const std::vector<POINT3D>& newPoints,
                                 const Matrix& R, const Matrix& t);
    
    /**
     * @brief 点云下采样
     */
    static void VoxelDownsample(const std::vector<POINT3D>& input,
                                std::vector<POINT3D>& output,
                                float voxelSize);
    
    /**
     * @brief 统计滤波去除离群点
     */
    static void RemoveStatisticalOutliers(const std::vector<POINT3D>& input,
                                          std::vector<POINT3D>& output,
                                          int nbNeighbors = 20,
                                          float stdRatio = 2.0f);
    
    /**
     * @brief 计算点云包围盒
     */
    static void ComputeBoundingBox(const std::vector<POINT3D>& points,
                                    float& minX, float& minY, float& minZ,
                                    float& maxX, float& maxY, float& maxZ);
    
    /**
     * @brief 归一化点云
     */
    static void NormalizePointCloud(std::vector<POINT3D>& points,
                                     float& centroidX, float& centroidY, float& centroidZ,
                                     float& scale);
    
    /**
     * @brief 反归一化点云
     */
    static void DenormalizePointCloud(std::vector<POINT3D>& points,
                                       float centroidX, float centroidY, float centroidZ,
                                       float scale);
    
    /**
     * @brief 从旋转矩阵提取角度（弧度）
     */
    static float ExtractRotationAngle(const Matrix& R);
    
    /**
     * @brief 打印进度信息
     */
    void PrintProgress(const char* fmt, ...) const;
};
