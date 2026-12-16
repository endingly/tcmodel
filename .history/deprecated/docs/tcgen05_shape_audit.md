# 单 CTA 稠密 FP16 整指令独立审计

2026-12-15，架构 A 为 `/root`，独立审计 A 为 `/root/audit_tcgen05`。设计初审和实现复审均**通过**。结论适用于 `MmaPipelineConfig::tcgen05_fp16()` 的单流水线、驻留操作数实验。复审范围由[源码和可执行文件指纹](experiments/tcgen05_shape/provenance.json)标识，覆盖 [fmodel 参考](../model/fmodel/src/fmodel.cpp)、[布局](../model/fmodel/src/tmem.cpp)、[整指令控制器](../model/cmodel/src/tcgen05_controller.cpp)、[四分区路由](../model/cmodel/src/mma_pipeline.cpp)和[性能驱动](../model/cmodel/examples/tcgen05_study.cpp)。

## 设计依据与整改

- [PTX ISA 表 48](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-kind-shapes)中，单 CTA 稠密、非 `.ws` 的 FP16 输入与 FP32 累加允许 M 为 64 或 128，N 从 8 到 256、步长 8，K 固定 16。共 64 种。保留 `16×8×16` 为内部块可以沿用原有 4×2 DP16 和独立小块回归。直接把四个小块当作四条指令会改变分配、退休和依赖边界。
- [PTX 数据通路布局 D 和 F](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-data-path-layout-organization)分别对应每分区 32 行和 16 行。M64 在各分区一致选用低半或高半。实现中每个块的 C/D 请求按 lane 路由到对应分区，数据通过真实时钟通道读写。每个分区各承担全矩阵的四分之一。
- 初版把每分区的 MMA 端口 FIFO 都开到 128 项，并用同一参数约束整指令和子块。复审时已拆出 `instruction_slots` 与 `contexts`，默认各 7。逐分区检查读请求、读返回、写请求、写确认各 32 项，每类合计 128。后端每拍发读、接读、发写、接确认各受 16 字或标签上限约束。分区内部仲裁和在途队列仍分别存在。
- 整指令每个活动块有 128 位写确认记录，收齐才释放块槽。整条命令按接收顺序退休。链后继在前一步响应握手后才能接收，跨步复用列，末步才返回只读快照。整指令完成状态保存在指令队列中。

## 复核证据

从仓库根目录可复跑以下命令。完整扫描写到独立输出目录。

```bash
b=out/fp16_root9/build/model/cmodel
"$b/tcgen05_tests" shapes
"$b/tcgen05_tests" chain
"$b/tcgen05_tests" reset
"$b/tcgen05_study" 64 8 7 256
"$b/tcgen05_study" 128 128 7 16
python3 scripts/study_tcgen05_shape.py "$b/tcgen05_study" --out out/tcgen05_review
```

直接运行上述三组[仓库测试](../model/cmodel/test/tcgen05_tests.cpp)均通过。另用独立的内存测试程序做了以下交叉核验，未向模型加入探针。

1. 枚举 M=0～257、N=0～265、K=0～33 的整数形状。仅上述 64 种合法。对每种合法形状令分配靠右对齐至第 512 列边界，逐元素独立核对行分区、lane 和列。命令行拒绝 M16N8 和 M64N20。
2. 混发全部 64 种形状，M64 走高半，所有 tag 均为 55，交错覆盖和累加，每 23 拍阻塞输出 5 拍。A/B 采用 −3～3 的可精确表示整数，累加初值为 `1000×行号+列号`。整数点积、fmodel 精确路径、结构路径及 cmodel 输出逐位一致。共 101,635 拍，C 读 401,408 字，D 写 811,008 字，分区计数均等，观测到 26 拍响应反压，峰值分配 256 KiB。
3. M64N24 三步链先覆盖再累加两次，覆盖 NaN、正负无穷、FP16 最小非零次正规值、最大有限值、抵消和舍入中点。分别在计算中和响应阻塞时复位，复用链号后校验通过。三步共 737 拍，C 无初始化，末步只导出一次，峰值 16 KiB。

独立复跑[扫描数据](experiments/tcgen05_shape/sweep.csv)的 48 个用例，包括最后补充的 8 个组合配置。各字段与实测一致，逐行复算了形状、块数、访存、容量及退休吞吐，源码与二进制指纹均匹配。取 1.5 GHz、每次乘加计两个 FLOP，预热 8 条，下表采用默认资源。首发和首退从首指令接收拍起算。

| 形状 | 内部块 | 首发 / 首退拍 | 统计指令数 | 窗口拍数 | 退休 GFLOP/s | 发射 GFLOP/s |
|---|---:|---:|---:|---:|---:|---:|
| M64N8K16 | 4 | 22 / 138 | 256 | 16,384 | 384.0000 | 384.0000 |
| M128N128K16 | 128 | 22 / 2,107 | 16 | 32,776 | 383.9063 | 384.0000 |

按一套阵列每拍 8 个点积，两个形状的纯算术下限分别为 64 和 2,048 拍。独立在途指令可以覆盖首尾开销。短窗口的退休工作量与同窗发射工作量可相差数拍，例如 M128N80 的退休值 384.1501，发射值 384.0000。峰值判定看发射值，仍为 384 GFLOP/s。

组合候选采用 6 个块上下文、2 个指令槽和每拍 32 字的 A/B 读带宽，8 个抽样形状的发射和退休均为 384 GFLOP/s。M64N8 的 TMEM 峰值从 112 KiB 降至 32 KiB，M128N128 从 256 KiB 降至 128 KiB。N256 仍会占满列。该候选的性能证据限于这 8 组独立同形指令流，64 种形状的混发正确性验证采用默认资源。

## 边界与风险

- 单指令 A/B 仅驻留 `32×(M+N)` 字节，当前子块调度实际读 `8×M×N` 字节。共享存储释放在后续时钟更新阶段提交，M64N8 的 7 条驻留对应 16,128 B 有效 A/B，物理分配峰值 18,432 B。初始化和末步快照导出不计拍。
- TMEM 列按至少 32 列且向上取二次幂分配。按命令申请独立连续区属于研究假设。[PTX 分配指令](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-instructions-tcgen05-alloc-dealloc-relinquish-alloc-permit)还有同 CTA 分配次序等约束，未在此建模。两条未完成 N256 链即可占满列，发送方应优先提交后继步，避免等待新列的请求阻塞单输入口。
- 结论限于单客户端的整指令模型。四分区均有请求仍不能证明多流水线共享下的公平性和持续带宽。保留全 K16 精确规约后形成 36 位浮点根、再累加 FP32 C 的工程语义。本次未验证 B200 芯片逐位数值、物理频率、面积或实际执行拍数。
