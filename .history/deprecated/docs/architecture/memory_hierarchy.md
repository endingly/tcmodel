# 存储层次、寻址与数据生命周期

[参考规格与索引](blackwell_reference.md) · [带宽预算](bandwidth_budget.md) · [容量核算](resource_budget.md)

## 各层分别承担什么流量

| 层级 | 所属范围与容量口径 | 当前模型中的作用 |
|---|---|---|
| HBM3e | 单 GPU 最高 180 GB，平台换算带宽见[整卡架构](gpgpu_architecture.md) | 外部输入与最终结果。暂无周期模型 |
| L2、片上及跨裸片互连 | GPU 共享，切片数、路径和时延待核实 | 只核算流量，命中率待测 |
| 统一 L1 / 纹理 / SMEM | Published，每 SM 合计 256 KiB，可划给 SMEM 的上限 228 KiB | 研究默认把全部 256 KiB 用于 SMEM。未模拟 L1、纹理替换或动态划分 |
| RF | Published，每 SM 64 K 个 32 bit 寄存器 | 计入通用线程预算。现有 A/B 面板存储另计 |
| TMEM | Published，每 SM 256 KiB，独立于 RF 和 SMEM | FP32 C/D 原位更新。支持两条流水与额外压力端口 |
| 面板、结果帧、根表和 FIFO | Assumed，每条矩阵流水私有 | 由收集、归约与返回路径持有，按有效载荷和控制状态分别核算 |

公开容量的来源见[规格表](blackwell_reference.md)。SMEM、RF、TMEM 分别记账，不能相互抵消超额。统一存储已包含 SMEM，只计一次。

## SMEM 的三个配置

[Blackwell 调优指南](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html#unified-shared-memory-l1-texture-cache)列出的 B200 SMEM 划分量为 0、8、16、32、64、100、132、164、196、228 KiB。CUDA 每 CTA 保留 1 KiB，静态分配上限 48 KiB，超过时需显式选择动态共享内存。

| 口径 | 每 SM | 双流水每侧 | 用途 |
|---|---:|---:|---|
| Published 最大划分量对照 | 228 KiB | 114 KiB | cmodel 只限制总容量。每 CTA 预留与启动规则仍需另外核算 |
| Assumed 研究默认 | 256 KiB | 128 KiB | 验证容量充足时的供应限制 |
| Experimental 历史重放 | 128 KiB | 64 KiB | 重现[布局与读序实验](../tcgen05_smem.md)，仅为工程选点 |

[双流水实现](../../model/cmodel/src/dual_mma_pipeline.cpp)将顶层总量均分，局部地址从零开始，分区之间没有借用。两侧分别拥有 32 个 bank。此模型能检查每侧排队与冲突，跨侧共用同一组 bank 的竞争仍需另测。

## 从矩阵坐标到取数

1. 软件或编译器选主维、基址和合法的 swizzle 描述符。硬件解释描述符，生产者和消费者需使用相容的物理布局。[PTX 共享内存描述符](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-shared-memory-descriptor)定义字段。
2. [功能映射](../../model/fmodel/src/smem.cpp)以整矩阵为坐标系。A 使用 M 和 K，B 使用 N 和 K。FP16 原型支持 K-major、MN-major 和交错、32/64/128 B 三种 16 B 原子置换。描述符相对地址字段以 16 B 为单位，按 18 位字节地址范围校验。
3. [收集器](../../model/cmodel/src/operand_collector.cpp)按面板去重并生成带返回路由的读请求。物理升序遇到不同布局会产生不同逻辑顺序。无 XOR 的 K-major 也可能达到高吞吐。
4. [SMEM 时序](../../model/cmodel/src/banked_memory.cpp)对请求排队、授权并返回。CUDA 通用共享内存采用连续 32 bit 字轮换映射至 32 个 bank，见[NVIDIA 最佳实践](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-and-memory-banks)。Tensor Core 内部专用读口组织仍属工程假设。

## TMEM 何时可释放

[PTX 分配规则](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tensor-memory-allocation)按列分配，最小 32 列，分配数为二次幂，每列覆盖 128 行。每整列 512 B。工程的 M64 半区复用是[实验选项](../tcgen05_residency.md)，不改变 PTX 可见的整列分配规则。

| 阶段 | 本工程的事件及计时 |
|---|---|
| 初始 | 为链申请 C/D 区域，累加模式载入 C。驻留初始化免拍 |
| 计算 | 读 C，完成 K16 和 FP32 加法，提交 D 并等待标签确认。覆盖模式省去初始 C 读 |
| 链内 | 依赖按可见性约束解除。配置允许时按段交接，后继复用原分配。中间响应不携带 D |
| 末步 | 写确认收齐后取得只读校验快照。响应受反压时保留所有权，握手后释放 |
| 外部消费 | 实际 TMEM 读取、转存及 HBM 写回尚未计时，未来应把消费完成纳入复用条件 |

工程采用四分区、每分区 32 bank，默认映射为 `(local_lane XOR (column << 2)) mod 32`，按来源轮询。映射、时延和 1R1W / 1RW 端口选择均可在[已有审计](../tmem_mapping_audit.md)中追溯。它们不构成对 B200 物理布线的断言。
