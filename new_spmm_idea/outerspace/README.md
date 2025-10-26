# OuterSPACE 周期精确模拟器

基于论文 "OuterSPACE: An Outer Product based Sparse Matrix Multiplication Accelerator" 的C++周期精确模拟器实现。

## 概述

OuterSPACE是一个针对稀疏矩阵乘法(SPMM)的高度可扩展、能效优化的可重配置加速器架构。本模拟器实现了论文中描述的SPMD风格异步处理、可重配置缓存层次结构，以及高效的外积算法。

## 架构特点

### 核心组件
- **256个处理元件(PE)**: 16个处理瓦片 × 16个PE，SPMD异步执行
- **可重配置缓存**: L0缓存可动态切换为scratchpad内存
- **高速crossbar**: 16×16和4×4非相干交换网络
- **HBM 2.0**: 16个64位通道，总带宽128 GB/s
- **两阶段外积算法**: multiply和merge阶段的优化映射

### 硬件规格 (来自论文 Table 2)
- **PE时钟频率**: 1.5 GHz
- **处理架构**: 256个PE (16瓦片 × 16PE/瓦片)
- **内存层次**:
  - PE scratchpad: 1 kB
  - L0缓存: 4 kB, 4路, 16端口 (multiply阶段)
  - L0 scratchpad: 2 kB (merge阶段)
  - L1缓存: 4 kB, 2路, 16端口
- **互连网络**: 16×16和4×4 crossbar
- **主存**: HBM 2.0, 16×64位通道 @ 8000 MB/s
- **工艺参数**: 32nm, 87 mm², 24W

### 关键创新
1. **SPMD异步处理**: vs GPU的SIMD锁步执行
2. **可重配置缓存**: multiply阶段共享缓存 ↔ merge阶段私有scratchpad
3. **外积算法优化**: 消除冗余内存访问和索引匹配
4. **动态内存管理**: 预测性分配减少开销

## 编译和运行

### 编译要求
- C++17兼容编译器 (GCC 7+ 或 Clang 5+)
- Make工具

### 编译方法
```bash
# 编译模拟器
make

# 清理构建文件
make clean
```

### 运行方法

#### 1. 快速测试
```bash
# 运行快速测试 (64×64矩阵，5%密度)
make test

# 或直接运行
./outerspace_simulator --quick
```

#### 2. 完整基准测试
```bash
# 运行完整基准测试套件
make benchmark

# 运行R-MAT power-law图基准测试
make rmat
```

#### 3. 自定义矩阵文件
```bash
# 生成示例矩阵文件
make generate_test_matrices

# 使用矩阵文件测试
make test_file

# 或指定自己的矩阵文件
./outerspace_simulator --file matrix.txt
```

#### 4. 查看帮助
```bash
./outerspace_simulator --help
```

## 算法实现

### 外积乘法算法
OuterSPACE实现了高效的外积乘法：
```
C = A × B = Σ(ai × bi)  // ai是A的第i列，bi是B的第i行
```

分为两个阶段：
1. **Multiply阶段**: 并行计算所有外积，生成部分乘积矩阵
2. **Merge阶段**: 将部分乘积累加合并为最终结果

### SPMD执行模型
- **异步执行**: PE之间可以不同步执行，避免GPU的warp发散问题
- **数据共享**: multiply阶段共享只读数据，merge阶段完全独立
- **动态负载均衡**: 工作可以在PE之间动态分配

## 性能特性

### 相比传统方法的优势
- **消除索引匹配**: 外积中每对非零元素都产生有意义输出
- **最大化数据重用**: 行B的所有元素与列A的所有元素共享
- **最小化加载**: 完成外积计算后数据可立即丢弃

### 架构优化
- **可重配置内存**: 根据计算阶段动态优化数据访问模式
- **非相干crossbar**: 减少同步开销，提升能效
- **受控数据获取**: 精确控制内存访问，减少浪费

## 基准测试

### 合成矩阵测试
- 不同大小: 128, 256, 512, 1024
- 不同密度: 0.001%, 0.01%, 0.05%, 0.1%
- 随机和规律分布对比

### R-MAT图测试
- Power-law图: 符合真实网络特征
- 参数: A=0.57, B=C=0.19 (Graph500标准)
- 顶点数: 5,000 to 80,000

### 真实数据集
模拟SuiteSparse和SNAP数据集特征：
- 社交网络: Facebook, 电子邮件网络
- 引用网络: 论文引用图
- 道路网络: 加州路网
- 科学计算: 有限元、流体动力学

## 性能指标

### 输出解释
- **GFLOPS**: 有效计算操作吞吐量
- **PE Utilization**: 256个PE的平均利用率
- **Cache Hit Rate**: L0/L1缓存命中率
- **Bandwidth Utilization**: HBM带宽利用率
- **Phase Analysis**: multiply vs merge阶段性能对比

### 与论文对比
- **目标性能**: 2.9 GFLOPS
- **能效**: 0.12 GFLOPS/W
- **相比MKL**: 7.9× 平均加速比
- **相比cuSPARSE**: 13.0× 平均加速比
- **相比CUSP**: 14.0× 平均加速比

## 架构对比 (OuterSPACE vs SpArch)

| 特征 | OuterSPACE | SpArch |
|------|------------|--------|
| **处理模式** | SPMD异步 | 流水线同步 |
| **内存层次** | 可重配置缓存 | 固定merge tree |
| **算法核心** | 外积multiply+merge | 矩阵压缩+Huffman调度 |
| **并行策略** | 256个异步PE | 64路归并树 |
| **优化重点** | 数据共享模式 | DRAM访问最小化 |

## 开发和扩展

### 代码结构
```
outerspace/
├── outerspace_simulator.hpp      # 基础类和配置
├── processing_element.hpp        # PE和ALU-FPU实现
├── reconfigurable_cache.hpp      # 可重配置缓存系统
├── processing_tile.hpp           # 处理瓦片和LCP
├── outer_product_algorithm.hpp   # 外积算法实现
├── outerspace_system.hpp         # 系统整合
├── main_simulator.cpp            # 主程序和基准测试
├── Makefile                      # 编译配置
└── README.md                     # 说明文档
```

### 扩展功能
1. **增加PE数量**: 支持更大规模的并行处理
2. **优化调度算法**: 改进工作分配和负载均衡
3. **增强内存模型**: 更精确的HBM和缓存模拟
4. **支持不同矩阵格式**: CSR, CSC, COO等格式转换

## 实验验证

### 算法正确性
- 外积计算结果验证
- 部分乘积矩阵合并正确性
- 与传统内积方法结果对比

### 性能分析
- multiply vs merge阶段性能平衡
- PE利用率和负载均衡
- 内存带宽利用率
- 缓存配置效果

### 可扩展性
- 矩阵大小扩展性能
- 密度变化影响
- PE数量扩展效果

## 已知限制

1. **简化的动态内存分配**: 使用简化模型代替完整的spill-over机制
2. **gem5集成**: 当前使用内置模型，未与gem5深度集成
3. **缓存模型**: 简化了CACTI能耗和时序模型

## 故障排除

### 编译问题
- 确保C++17支持
- 检查头文件包含路径

### 运行问题
- 检查矩阵文件格式
- 调整最大周期限制

### 性能调试
- 使用小矩阵验证算法正确性
- 检查PE利用率和缓存配置

## 参考文献

Pal, S., Beaumont, J., Park, D. H., Amarnath, A., Feng, S., Chakrabarti, C., Kim, H. S., Blaauw, D., Mudge, T., & Dreslinski, R. (2018). OuterSPACE: An outer product based sparse matrix multiplication accelerator. *2018 IEEE International Symposium on High Performance Computer Architecture (HPCA)*, 724-736.

## 与SpArch的比较

OuterSPACE和SpArch都针对稀疏矩阵乘法，但采用了不同的架构哲学：

- **OuterSPACE**: 通过SPMD和可重配置内存适应算法的两个阶段
- **SpArch**: 通过专门的硬件单元和调度优化单一数据流

两种方法都代表了领域专用架构的重要创新，为稀疏计算加速提供了不同的解决方案。
