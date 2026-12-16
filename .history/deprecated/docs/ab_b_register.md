# FP16 八流水 B 返回数据寄存一级

2026-12-16 · [直写对照](ab_b_direct.md) · [独立 A 审计](ab_b_register_audit.md) · [回放](experiments/ab_b_register/sweep.csv) · [位预算](experiments/ab_b_register/storage.csv) · [指纹](experiments/ab_b_register/metadata.json)

**建议在下一轮 B 面板实验中使用 `parallel` 和每路 4 行返回信用。** 142 组的逐拍发射量和逐条退休拍与直写及原载荷 FIFO 一致。独立写口允许数据多走一拍，同时保留原来的就绪时间。两种寄存模式均保留为显式候选，暂不切换工程默认值。

## 四行信用下的结果

| 负载 | direct 与 parallel 窗口拍 | serial 窗口拍 | parallel 退休 GFLOP/s | serial 退休 GFLOP/s |
|---|---:|---:|---:|---:|
| M128N256 独立长测 | 16,384 | 16,384 | 3,072.00 | 3,072.00 |
| M128N256 两步链 | 4,096 | 4,096 | 3,072.00 | 3,072.00 |
| M64N40 两步链尾块 | 484 | 488 | 2,031.07 | 2,014.43 |
| M128N8 单驻留、提前两块 | 716 | 722 | 549.18 | 544.62 |
| M128N136 四步链、停收与固定竞争 | 2,973 | 3,037 | 2,248.46 | 2,201.08 |
| M128N256 四步链、停收与 TMEM 负载 | 5,311 | 5,444 | 2,369.22 | 2,311.34 |
| M64N40 停收和叶端错峰 `b_fork_11_47` | 795 | 848 | 1,854.79 | 1,738.87 |

满宽 K16 长测在预热后统计 32 条指令。并行方案发射与退休均达八流水合计 3,072 GFLOP/s，含启动和排空共 19,528 拍，折合 3,060.67 GFLOP/s。全程锁存 155,648 行，全部在写入面板的当拍公布，其中 155,640 次写入与下一行锁存重叠，155,584 次与同 bank 异行读取并发。串行方案窗口同样满发，全程多 1 拍。

不暂停收集器的 100 组中，从锁存到公布，并行每行等 1 拍，串行等 2 拍。42 组慢收集器中，按每组平均，并行等 1.059 至 1.161 拍，串行等 2.076 至 2.165 拍。串行使可读时间和后续仲裁相位改变。相对直写，64 组窗口变长，62 组持平，16 组缩短 1 至 3 拍。全程则有 91 组变长，49 组持平，2 组缩短 1 拍。窗口增幅最大的一组多用 53 拍，增加 6.67%，全程多 68 拍。不能从窗口持平推断轨迹相同。

## 为什么标签峰值不能决定信用深度

补测只改变每路 B 信用数，其他参数沿用 `control/wide` 和 `control/tail`。表中为退休窗口拍数。满宽两行与三行的结果也经[独立复跑](ab_b_register_audit.md)。

| 负载与模式 | 2 行 | 3 行 | 4 行 |
|---|---:|---:|---:|
| M128N256 独立，parallel | 4,096 | 4,096 | 4,096 |
| M128N256 独立，serial | 6,144 | 4,096 | 4,096 |
| M64N40 两步链，parallel | 484 | 484 | 484 |
| M64N40 两步链，serial | 573 | 488 | 488 |

满宽这六次的 FIFO 标签峰值均为 1。串行连续供数时，拍初有一个旧标签等待公布，一行寄存数据已预留入队位置，本拍再接一行要第三个信用。只有两个信用时，每三拍最多接两行，实测 2,048 GFLOP/s，全程出现 28,664 个 B 端口等待拍。并行把寄存行和它的标签合计为一次占用，两行信用即可维持这组连续流。停收时并行的标签峰值可达 4，因此继续保留四行信用。

## 数据先锁存，根端何时可读

[配置](../model/cmodel/include/cooperative_mma.hpp)保留 `BReturn::payload` 默认值。下表后三种模式使用已预留的 B 面板行，每路每拍可写一行，按列奇偶分成两个 1R1W bank。写口独立于收集器停收。假定目标信用充足且无停收，t 为共享块仲裁成功拍。

| B 返回方式 | t | t+1 | 最早公布 | 根端最早读 |
|---|---|---|---|---|
| payload | 载荷与标签入队 | 收集器写面板 | t+1 | t+2 |
| direct | 写面板，标签入队 | 收集器公布 | t+1 | t+2 |
| parallel | 锁存数据，标签入队 | 写面板，可同拍公布 | t+1 | t+2 |
| serial | 锁存数据，预留标签信用 | 写面板，标签入队 | t+2 | t+3 |

[共享块](../model/cmodel/src/operand_fabric.hpp)把 8 个 32 位字复制到每个获准目标的[寄存器](../model/cmodel/src/operand_study.hpp)后，即可扣除相应租期。最后一个接收者完成锁存后，数据不再依赖原块。旧行下拍一定写入，寄存器可同拍收新行。已有的 `grant_register` 只寄存授权且保留源块，本实验关闭该选项。

并行模式下，仲裁拍从请求头取出 6 位路由，分别记录面板号、代次和列号。下一拍先写数据，[收集器](../model/cmodel/src/operand_collector.cpp)在根端取数后才处理最多两个旧标签。即使本拍写入的行同步置有效，根端也只能下拍读取。暂停只延迟公布，已写入未公布的行继续占用面板和标签。串行模式的寄存行也占一个返回信用，写入时用该信用排队。两者均按拍初空位仲裁，不能预支当拍出队的信用。同步复位丢弃整级数据、在途标签和旧面板状态。

## 资源和物理假设

八路各有 3 个 8 行 B 面板、16 行请求、4 行返回信用。每分区 3 个 A 槽，共用 3 个预取块，广播采用 `direct_leaf`。SMEM 和 TMEM 仍各为 256 KiB/SM。沿用[原预算](experiments/ab_b_direct/storage.csv)，供数存储含控制和广播，单列于 SMEM、TMEM 和计算数据通路之外。

| 每 SM | payload | direct | parallel 或 serial |
|---|---:|---:|---:|
| B 面板 | 6 KiB | 6 KiB | 6 KiB |
| B 返回 FIFO 数据 | 1 KiB | 0 | 0 |
| 返回路由与队列状态 | 232 bit | 232 bit | 232 bit |
| 新增寄存器 | 0 | 0 | 8 × (256 + 6 + 1) bit |
| 供数总计 | 39.5563 KiB | 38.5563 KiB | 38.8131 KiB |
| 相对默认节省 | 0 | 1,024 B | 761 B |

寄存方案比直写多 256 B 数据和 7 B 控制。完整序号、地址、时间戳及断言镜像仅在仿真中用于核对。寄存器将面板写译码和数据写入移到下一拍。块仲裁、读取、跨路传递到寄存器仍须在一拍内完成，并行模式还需同拍送出标签。若面板写口可停顿，须重新建模弹性缓冲、信用和公布条件。此处未验证物理时序、面积和功耗。

## 复现和计数

[回放脚本](../scripts/study_ab_b_register.py)使用[上轮 direct 的完整参数及轨迹摘要](experiments/ab_b_direct/sweep.csv)。每种模式回放 142 组。其中 42 组在流水 0 每 53 拍的前 11 拍停收 A/B 返回，其余 100 组仍可施加叶端反压和第三方 TMEM 访问。沿用 [direct 的计时边界](ab_b_direct.md)。在假设 1.5 GHz、乘加计 2 FLOP 下，第 4 条指令退休次拍起，到后续 count 条指令退休当拍止。发射按窗口内实际乘积计，退休按完整指令计。全程含启动、已承诺尾部和第三方排空，C 初始化及 D 写确认后只读快照校验、导出不计拍。

[驱动](../model/cmodel/examples/tcgen05_chain_head_study.cpp)检查 FP32 结果、标签、释放和排空。[计数器](../model/cmodel/examples/ab_capacity.hpp)要求排空后锁存、写入、公布行数与寄存占用行拍相等。`overlap_writes` 计写旧行同时收新行，`write_publish` 计同一行写入和公布同拍。并行的未公布行拍等于 `tag_cycles`，串行另加 `register_cycles`。除以公布行数即 `mean_to_publish`。事件均为全程累计。并行对照逐列核对旧表，除模式名和受写入移拍影响的 `paused_writes`、`same_bank_rw` 外均须一致。轨迹摘要包含每拍发射量和每条指令退休拍。

```bash
cmake --build out/fp16_root9/build -j8
ctest --test-dir out/fp16_root9/build -j8 --output-on-failure
python3 scripts/study_ab_b_register.py --jobs 22
```

复现信用补测可运行以下命令。每组输出的 `end - begin` 为窗口拍数，`b_sink_wait` 为全程等待端口拍。

```bash
exe=out/fp16_root9/build/model/cmodel/tcgen05_chain_head_study
for mode in parallel serial; do
  for depth in 2 3 4; do
    "$exe" 128 256 1 8 auto none 0 mainline 0 /tmp/b-wide.trace none "3,3,3,16,4,$depth" "$mode"
    "$exe" 64 40 2 8 auto fixed 0 mainline 0 /tmp/b-tail.trace none "3,3,3,16,4,$depth" "$mode"
  done
done
```
