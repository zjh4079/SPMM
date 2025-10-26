# SpArch 周期精确模拟器

基于论文 "SpArch: Efficient Architecture for Sparse Matrix Multiplication" 的C++周期精确模拟器实现。

## 概述

SpArch是一个专门针对稀疏矩阵乘法(SPMM)的硬件加速器架构，通过联合优化输入和输出数据重用来提升性能。本模拟器实现了论文中描述的所有关键组件和优化技术。

## 架构组件

### 核心模块
- **Comparator Array**: 16×16层次化比较器阵列，支持并行归并
- **Merge Tree**: 6层归并树，最多同时归并64个数组
- **Matrix Condensing**: 矩阵压缩技术，将部分矩阵数量减少3个数量级
- **Huffman Tree Scheduler**: 近似最优的归并调度策略
- **Row Prefetcher**: 具有近似最优缓冲区替换策略的行预取器

### 硬件参数 (来自论文 Table I)
- 时钟频率: 1GHz
- 比较器阵列: 16×16 (4×4 顶层 + 4×4 底层)
- 归并树: 6层，64路并行
- 乘法器: 2组，每组8个双精度浮点乘法器
- 预取缓冲区: 1024行 × 48元素/行 × 12字节/元素
- 主存: 16×64位 HBM通道，每通道8GB/s带宽

## 编译和运行

### 编译要求
- C++17 兼容的编译器 (GCC 7+ 或 Clang 5+)
- Make 工具

### 编译方法
```bash
# 编译模拟器
make

# 或者显式指定目标
make all
```

### 运行方法

#### 1. 快速测试
```bash
# 运行快速测试 (32×32矩阵，10%密度)
make test

# 或直接运行
./sparch_simulator --quick
```

#### 2. 完整基准测试
```bash
# 运行完整基准测试套件
make benchmark

# 或直接运行
./sparch_simulator --benchmark
```

#### 3. 使用自定义矩阵文件
```bash
# 生成示例矩阵文件
make generate_test_matrices

# 使用矩阵文件进行测试
make test_files

# 或指定自己的矩阵文件
./sparch_simulator --file matrix_a.txt matrix_b.txt
```

#### 4. 查看帮助信息
```bash
./sparch_simulator --help
```

## 矩阵文件格式

输入矩阵文件格式为简单的文本格式:
```
<行数> <列数>
<行索引> <列索引> <值>
<行索引> <列索引> <值>
...
```

示例:
```
3 3
0 0 1.5
0 2 2.3
1 1 3.1
2 0 -1.2
2 2 4.7
```

## 模拟器功能特性

### 周期精确模拟
- 每个模块都有 `clock_update()` 和 `clock_apply()` 方法
- 模拟硬件中的触发器确保信号正确更新
- 精确的流水线和FIFO建模

### 性能监控
- DRAM访问计数
- 缓存命中率统计
- 乘法和归并操作计数
- 详细的每个模块性能分析

### 基准测试套件
- 合成矩阵测试 (不同大小和密度)
- 模拟真实世界数据集特征
- 性能比较和分析
- CSV格式结果输出

## 实验设置

根据论文，硬件参数**不需要**根据运行模拟器的主机CPU进行调整，因为:

1. **模拟目标**: 模拟器模拟的是SpArch硬件加速器，而非主机CPU
2. **参数含义**: Table I中的参数描述SpArch加速器的硬件规格
3. **可重现性**: 保持与原论文相同的参数确保结果可比较

## 输出解释

### 性能计数器
- **Total Cycles**: 总执行周期数
- **DRAM Reads/Writes**: DRAM访问次数
- **Multiply Operations**: 乘法操作次数  
- **Merge Operations**: 归并操作次数
- **Cache Hit Rate**: 行预取器缓存命中率

### 优化效果
模拟器会显示各个优化技术的效果:
- Matrix Condensing: 减少部分矩阵数量
- Huffman Scheduler: 优化归并顺序
- Row Prefetcher: 提升输入数据重用
- Pipeline Merge: 重叠计算和归并阶段

## 开发和扩展

### 代码结构
```
sparch/
├── sparch_simulator.hpp      # 基础类和配置
├── comparator_array.hpp      # 比较器阵列实现
├── merge_tree.hpp           # 归并树实现
├── matrix_condensing.hpp    # 矩阵压缩实现
├── huffman_scheduler.hpp    # Huffman调度器实现
├── row_prefetcher.hpp       # 行预取器实现
├── sparch_system.hpp        # 系统整合
├── sparse_matrix.cpp        # 稀疏矩阵操作
├── main_simulator.cpp       # 主程序和测试
├── Makefile                 # 编译配置
└── README.md               # 说明文档
```

### 添加新功能
1. 继承 `SpArchModule` 基类
2. 实现 `clock_update()` 和 `clock_apply()` 方法
3. 在 `SpArchSystem` 中集成新模块

## 已知限制

1. **简化的DRAM模型**: 当前实现使用简化的DRAM延迟模型
2. **部分实现**: 一些复杂的硬件细节被简化以专注于主要算法
3. **测试数据**: 默认使用合成数据，可加载真实数据集进行更准确测试

## 参考文献

Zhang, Z., Wang, H., Han, S., & Dally, W. J. (2020). SpArch: Efficient Architecture for Sparse Matrix Multiplication. *2020 IEEE International Symposium on High Performance Computer Architecture (HPCA)*, 261-274.

## 故障排除

### 编译错误
- 确保使用支持C++17的编译器
- 检查是否安装了必要的开发工具

### 运行时问题  
- 检查输入矩阵文件格式是否正确
- 确保有足够的内存运行大矩阵测试
- 使用 `--quick` 选项进行初步测试

### 性能问题
- 大矩阵可能需要较长时间模拟
- 可以通过修改最大周期限制来控制模拟时间
- 使用较小的测试矩阵进行快速验证

## 联系信息

这是SpArch论文的开源实现，用于研究和教育目的。如有问题或改进建议，欢迎提出Issue或Pull Request。
