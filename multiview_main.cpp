/**
 * @file multiview_main.cpp
 * @brief 多视角点云配准主程序入口
 * 
 * 使用 RobustGoICP 作为核心配准算法，支持多视角点云的全局配准
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <ctime>

#include "multiview_robust_goicp.h"

void PrintUsage(const char* progName)
{
    printf("========================================\n");
    printf("Multi-view Point Cloud Registration\n");
    printf("Based on RobustGoICP\n");
    printf("========================================\n\n");
    
    printf("Usage:\n");
    printf("  %s [options]\n\n", progName);
    
    printf("Required Options:\n");
    printf("  -d <folder>    Point cloud data folder\n");
    printf("  -p <pattern>   Filename pattern (e.g., \"3D_pcd%%d.txt\")\n");
    printf("  -n <count>     Number of point clouds\n\n");
    
    printf("Optional Options:\n");
    printf("  -c <config>    Config file path (default: config_multiview.txt)\n");
    printf("  -o <output>    Output directory (default: ./multiview_output)\n");
    printf("  -r <index>     Reference view index (default: 0)\n");
    printf("  -s <start>     Start index (default: 0)\n");
    printf("  -v             Verbose mode\n");
    printf("  -h             Show this help\n\n");
    
    printf("Examples:\n");
    printf("  %s -d ./data/teacher -p \"3D_pcd%%d.txt\" -n 7 -o ./output\n", progName);
    printf("  %s -d ./data/bunny -p \"scan%%03d.txt\" -n 10 -c custom_config.txt\n", progName);
}

int main(int argc, char* argv[])
{
    // 默认参数
    std::string dataFolder;
    std::string filePattern;
    std::string configPath = "config_multiview.txt";
    std::string outputDir = "./multiview_output";
    int numViews = 0;
    int startIdx = 0;
    int refIdx = 0;
    bool verbose = false;
    
    // 解析命令行参数
    for (int i = 1; i < argc; ++i)
    {
        if (strcmp(argv[i], "-d") == 0 && i + 1 < argc)
            dataFolder = argv[++i];
        else if (strcmp(argv[i], "-p") == 0 && i + 1 < argc)
            filePattern = argv[++i];
        else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc)
            numViews = atoi(argv[++i]);
        else if (strcmp(argv[i], "-c") == 0 && i + 1 < argc)
            configPath = argv[++i];
        else if (strcmp(argv[i], "-o") == 0 && i + 1 < argc)
            outputDir = argv[++i];
        else if (strcmp(argv[i], "-r") == 0 && i + 1 < argc)
            refIdx = atoi(argv[++i]);
        else if (strcmp(argv[i], "-s") == 0 && i + 1 < argc)
            startIdx = atoi(argv[++i]);
        else if (strcmp(argv[i], "-v") == 0)
            verbose = true;
        else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0)
        {
            PrintUsage(argv[0]);
            return 0;
        }
    }
    
    // 检查必要参数
    if (dataFolder.empty() || filePattern.empty() || numViews <= 0)
    {
        printf("[ERROR] Missing required parameters.\n\n");
        PrintUsage(argv[0]);
        return 1;
    }
    
    printf("\n");
    printf("========================================\n");
    printf("Multi-view Registration using RobustGoICP\n");
    printf("========================================\n\n");
    
    printf("Configuration:\n");
    printf("  Data folder: %s\n", dataFolder.c_str());
    printf("  File pattern: %s\n", filePattern.c_str());
    printf("  Number of views: %d (index %d~%d)\n", numViews, startIdx, startIdx + numViews - 1);
    printf("  Reference view: %d\n", refIdx);
    printf("  Config file: %s\n", configPath.c_str());
    printf("  Output dir: %s\n", outputDir.c_str());
    printf("\n");
    
    // 创建配准器
    MultiviewRobustGoICP registrator;

    // 加载配置：先设置默认值，再叠加配置文件，最后应用命令行覆盖项
    MultiviewConfig config; // defaults
    registrator.SetConfig(config);

    FILE* cfgTest = fopen(configPath.c_str(), "r");
    if (cfgTest)
    {
        fclose(cfgTest);
        printf("Loading config from: %s\n", configPath.c_str());
        registrator.LoadConfigFromFile(configPath);
    }
    else
    {
        printf("Config file not found, using defaults.\n");
    }

    // 命令行覆盖项（只覆盖输出目录和日志开关，避免把文件配置全覆盖掉）
    config = registrator.GetConfig();
    config.outputDir = outputDir;
    config.verbose = verbose;
    registrator.SetConfig(config);
    
    // 加载点云
    printf("\nLoading point clouds...\n");
    clock_t loadStart = clock();
    
    int loaded = registrator.LoadPointClouds(dataFolder, filePattern, startIdx, startIdx + numViews - 1);
    
    if (loaded < 2)
    {
        printf("[ERROR] Need at least 2 point clouds for registration.\n");
        return 1;
    }
    
    double loadTime = (double)(clock() - loadStart) / CLOCKS_PER_SEC;
    printf("Loaded %d point clouds in %.2fs\n", loaded, loadTime);
    
    // 执行配准
    printf("\nStarting multi-view registration...\n");
    clock_t regStart = clock();
    
    int validViews = registrator.RegisterAll(refIdx);
    
    double regTime = (double)(clock() - regStart) / CLOCKS_PER_SEC;
    printf("\nRegistration completed: %d/%d valid views in %.2fs\n", 
           validViews, loaded, regTime);
    
    // 评估质量
    RegistrationMetrics metrics = registrator.EvaluateQuality();
    
    printf("\n========================================\n");
    printf("Quality Report\n");
    printf("========================================\n");
    printf("Total views: %d\n", metrics.totalViews);
    printf("Valid views: %d\n", metrics.validViews);
    printf("Average error: %.6f\n", metrics.avgError);
    printf("Average fitness: %.4f\n", metrics.avgFitness);
    printf("Quality score: %.1f/100\n", metrics.qualityScore);
    printf("Total time: %.2fs\n", metrics.totalTime);
    
    // 保存合并结果
    std::string mergedPath = outputDir + "/merged_cloud.txt";
    // 注意：离群点过滤可能误删边界点（导致“弧形切边”）。默认由配置控制。
    config = registrator.GetConfig();
    registrator.SaveMergedCloud(mergedPath, config.finalMergedVoxelSize, config.finalMergedRemoveOutliers);
    
    // 保存变换
    std::string tfPath = outputDir + "/all_transforms.txt";
    registrator.SaveTransforms(tfPath);
    
    // 保存报告
    std::string reportPath = outputDir + "/final_report.txt";
    registrator.SaveQualityReport(reportPath);
    
    printf("\n========================================\n");
    printf("Results saved to: %s\n", outputDir.c_str());
    printf("========================================\n\n");
    
    return (validViews > 0) ? 0 : 1;
}
