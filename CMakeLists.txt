# CMakeLists.txt for MultiviewRobustGoICP (独立完整工程)
# 多视角点云配准模块 - 包含所有核心算法代码

cmake_minimum_required(VERSION 3.10)
project(MultiviewRobustGoICP)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 设置Release模式
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# 优化标志
if(MSVC)
    set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} /O2 /openmp")
    # MSVC警告抑制
    add_definitions(-D_CRT_SECURE_NO_WARNINGS)
else()
    set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3 -fopenmp")
endif()

# 头文件目录 (本地core文件夹)
include_directories(${CMAKE_SOURCE_DIR})
include_directories(${CMAKE_SOURCE_DIR}/core)

# 查找PCL（用于FPFH特征和热启动）
find_package(PCL 1.8 QUIET COMPONENTS common io features kdtree search registration)

if(PCL_FOUND)
    message(STATUS "PCL found: ${PCL_VERSION}")
    include_directories(${PCL_INCLUDE_DIRS})
    link_directories(${PCL_LIBRARY_DIRS})
    add_definitions(${PCL_DEFINITIONS})
    # 定义 HAVE_PCL 宏以启用 PCL 相关功能
    add_definitions(-DHAVE_PCL)
else()
    message(WARNING "PCL not found. FPFH warm start will be disabled.")
endif()

# ============================================
# 核心算法源文件 (core/ 文件夹)
# ============================================
set(CORE_SOURCES
    core/robust_goicp.cpp
    core/jly_3ddt.cpp
    core/matrix.cpp
)

set(CORE_HEADERS
    core/robust_goicp.h
    core/jly_3ddt.h
    core/jly_goicp.h
    core/jly_sorting.hpp
    core/jly_icp3d.hpp
    core/matrix.h
    core/nanoflann.hpp
)

# ============================================
# 多视角模块源文件
# ============================================
set(MULTIVIEW_SOURCES
    multiview_robust_goicp.cpp
    multiview_main.cpp
)

set(MULTIVIEW_HEADERS
    multiview_robust_goicp.h
)

# ============================================
# 可执行文件
# ============================================
add_executable(MultiviewGoICP
    ${MULTIVIEW_SOURCES}
    ${CORE_SOURCES}
)

# 链接库
if(PCL_FOUND)
    target_link_libraries(MultiviewGoICP ${PCL_LIBRARIES})
endif()

if(UNIX)
    target_link_libraries(MultiviewGoICP pthread)
endif()

# 安装
install(TARGETS MultiviewGoICP DESTINATION bin)

# 拷贝配置文件到构建目录
configure_file(config_multiview.txt ${CMAKE_BINARY_DIR}/config_multiview.txt COPYONLY)

# ============================================
# 输出信息
# ============================================
message(STATUS "========================================")
message(STATUS "MultiviewRobustGoICP 独立完整工程")
message(STATUS "========================================")
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "C++ Standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "PCL support: ${PCL_FOUND}")
message(STATUS "========================================")
