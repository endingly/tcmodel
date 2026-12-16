# 第四阶段 A · TMEM 对 DP8 流水线的影响

**同一套 TMEM 参数覆盖五个 K 的吞吐目标。** 使用 32 个 1R1W bank、XOR 映射、读写延迟各 2 拍，K=8 和 16 的单流水线持续吞吐分别为 194.03 和 311.09 GFLOPs，K=32、48、64 保持 384 GFLOPs。计算路径只接入一个分区。四分区存储已经建模，其余三个分区通过模块测试验证。

## 资源与工程边界

[NVIDIA PTX ISA 第 9.7.18 节](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)规定 SM100 的二维 TMEM 视图、列分配方式及 warp 的 Load/Store 访问范围。[Nsight Compute Profiling Guide 第 2.3.6 节](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#pipelines)将 TMEM 描述为 SM 子分区内的专用存储。[CUTLASS 编程指南](https://docs.nvidia.com/cutlass/4.5.2/media/docs/pythonDSL/mma_docs/tcgen05_programming.html)说明了累加矩阵驻留与覆盖模式。

本模型采用四个独立服务的 64 KiB 分区和统一列分配器，总容量 256 KiB。SMEM 仍为 64 KiB。每条 DP8 流水线保留 128 个 FP16 乘法器、112 个组内加法器、32 个额外 FP32 加法器、3 KiB 操作数缓存、3712 B 局部归约缓冲和 3648 B 输出调度缓冲。TMEM 的数据、端口、候选表、通道、元数据和互连资源另计。每分区的两个客户端分别为 MMA 和寄存器传输，后者在单流水线测量中空闲。TMEM 与 SMEM 之间没有自动复制。

每个独立请求或累加链按整列分配 32 列。M16N8 的有效 FP32 数据只有 512 B，单分区占用 4096 B，四个分区合计预留 16384 B。四个在途上下文合计 2048 B 有效数据、16 KiB 本分区预留、64 KiB 全 SM 预留。当前不对小矩阵做列内拼接。未来 12 条流水线若按 2×6 组成 32×48 输出，应让同一批的子块共享一次 64 列分配，每批每分区占 8 KiB，其中 6 KiB 有效。逐子块独占 32 列将导致容量浪费。

[功能契约](fmodel.md)定义数据与数值语义，[周期契约](cmodel_timing.md)定义访问顺序和反压。此处使用的 DP8 子块、bank 组织、访问延迟和带宽均属研究假设。未复刻 B200 的实际 SRAM 拓扑或完整指令集，未验证 RTL 频率和面积。

## 单流水线结果

沿用[第三阶段](fp16_phase3.md)的 4×4 DP8 可重配置后端、16 帧、2/4/4 FIFO、每集群 4 个最终端口、88 项根表、8×8 操作数组和 4 个上下文。A/B 输入驻留，输出始终可接收，时钟按 1.5 GHz 换算。每条指令都读取原始 C 并原位写回 D。表中为预热 512 条后测量 1024 条的退休吞吐，单位 GFLOPs。

| K | 统一存储 | TMEM 默认 lane、1 拍 | TMEM 候选 XOR、2 拍 | 候选含填充排空 | 目标 |
|---:|---:|---:|---:|---:|---:|
| 8 | 192.00 | 173.07 | 194.03 | 193.59 | 192 |
| 16 | 303.41 | 311.09 | 311.09 | 310.23 | 300 |
| 32 | 384.00 | 384.00 | 384.00 | 383.26 | 380 |
| 48 | 384.00 | 384.00 | 384.00 | 383.65 | 380 |
| 64 | 384.00 | 384.19 | 384.00 | 383.73 | 380 |

退休窗口取第 W 次至 W+N 次响应握手的拍号差，统计其间完成指令的 2MNK。有限窗口两端的在途工作量可能不同，例如默认 K=64 的窗口多退休了先前的工作，出现略高于 384 的数值。算术峰值始终为 384 GFLOPs。候选配置 N=128、256、512、1024，W=N/2，连续窗口变化均小于 0.1%。

### 短 K 对时序敏感

K=8 在默认 TMEM 下有 429568 个候选字等待拍，候选映射下为 0。统一存储到候选配置的 SMEM 流量从每指令 1536 B 降至 512 B，TMEM 每指令读写各 512 B。帧等待从 8192 降至 4607 拍。候选配置 TMEM 读写各使用约 25.3% 的端口能力。

仅消除 bank 冲突仍不足以解释吞吐。K=8、32 bank、1R1W、XOR 的短窗口扫描中，读写各 1、2、4 拍都没有 bank 冲突，分别达到 151.70、193.99、173.07 GFLOPs，对应帧等待 736、576、768 拍。读写时序会改变下游完成与下一批命令准入的相对位置。应在下一阶段用帧信用和命令准入波形定位原因，不能据此推断存储延迟越大越好。

4×8 分组、14 帧、XOR、1 拍的对照在 K=8 达到 196.61，但 K=16 和 K=64 只达到 253.36 和 307.20。推荐保留 16 帧、8×8 分组和 2 拍 XOR 作为后续研究起点。命令行默认仍为统一存储，启用 TMEM 时默认使用 lane、1 拍，便于复测两种对照。

## 连续累加

用四条交错的独立累加链比较链长 1、4、8、16，固定 W128/N256。链内每一步等待前一步全部 D 提交确认。K=64 各链长均为 384 GFLOPs。长度 16 时测量窗口有 14640 拍在等待前一步确认，其他链仍可推进。K=8 和 16 四种长度分别保持约 194.04 和 311.09 GFLOPs。

K=64、初始读取 C 的 16 步链在该窗口内实际读写 TMEM 各 32768 字，初始化和导出各 2048 字。每条指令平均初始化及导出各 32 B，独立指令为各 512 B。覆盖首步可再少读一次累加矩阵。初始快照和末步响应仅统计数据量，当前不计 DMA、寄存器导出或 epilogue 成本，因此不能由这个比例推导端到端加速比。

## 合成流量

独立的 `tmem_study` 按每源每 K 拍 128 个读和 128 个写产生流量。每个源处理 64 块，按列遍历 16×8 子块，两个方向使用不重叠区域。结果包括注入、反压和排空。合成测试固定 32 bank、读写各 1 拍，无 DP8 算术、依赖链或 A/B 供给。

| 源数 | K=64 目标字/拍/方向 | 1R1W XOR 实际字/拍/方向 |
|---:|---:|---:|
| 1 | 2 | 2.00 |
| 2 | 4 | 4.00 |
| 4 | 8 | 7.99 |
| 8 | 16 | 15.98 |
| 12 | 24 | 23.95 |

12 源 K=64 时，1R1W XOR 的源端阻塞为零，1RW XOR 只有 15.97 字/拍/方向。K=8 时，12 源满载请求为每方向 192 字/拍，1R1W XOR 实际只有 31.92。短 K 扩展仍需研究分区带宽和累加复用。这些数据仅反映单分区压力，不能用来宣称 12 条计算流水线达到某个算力。

## 复现

先在 Release 配置构建两个研究程序，以下 B 指构建目录下的 model/cmodel。

```sh
B=/tmp/tcmodel_arch_review/model/cmodel
"$B/mma_study" --dp 8 --m 16 --n 8 --k 8 --operand-buffers 24 \
  --operand-group-rows 8 --operand-group-columns 8 --frames-per-dp 16 \
  --l0-fifo 2 --l1-fifo 4 --l2-fifo 4 --reduction-architecture reconfigurable \
  --final-ports 4 --reduction-queue 88 --clock-mhz 1500 --memory-architecture tmem \
  --tmem-mapping xor --tmem-banks 32 --tmem-ports 1r1w --tmem-read-latency 2 \
  --tmem-write-latency 2 --warmup-requests 512 --measure-requests 1024
"$B/tmem_study" 12 64 32 1r1w xor
python3 scripts/deprecated/study_fp16_phase4.py "$B/mma_study" --output-dir /tmp/tmem-results --jobs 8
```

[实验脚本](../scripts/deprecated/study_fp16_phase4.py)逐次校验退休拍号、工作量、写回、初始化、导出和分配释放。共 133 组 MMA 测量及 90 组合成流量。归档提供[测量摘要](experiments/fp16_phase4a/summary.csv)、[合成压力结果](experiments/fp16_phase4a/synthetic.csv)、[命令与完整计数器](experiments/fp16_phase4a/results.json.gz)及[指纹](experiments/fp16_phase4a/provenance.json)。
