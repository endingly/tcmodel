# FP16 实验脚本

顶层保留完整 FP16 流水、DP8 和共用实验工具。[DP16 历史实验](../.history/dp16/README.md)含固定 K16 配对、原生 DP16 和后端研究。

| 入口 | 用途 | 需要的历史数据（相对 `docs/experiments/`） |
| --- | --- | --- |
| [study_tcgen05_residency.py](study_tcgen05_residency.py) | [M64 半区分配与 M128 A/B 预取对照](../docs/tcgen05_residency.md) | 无 |
| [study_tcgen05_switch.py](study_tcgen05_switch.py) | [M128N256K16 提前调度与同链分段交接](../docs/tcgen05_switch.md) | 无 |
| [study_tcgen05_pressure.py](study_tcgen05_pressure.py) | [A/B 读宽、三方 TMEM 争用和末次 D 写请求](../docs/tcgen05_pressure.md) | 无 |
| [study_tcgen05_smem.py](study_tcgen05_smem.py) | [FP16 完整矩阵 SMEM 布局、B 读序与结果帧对照](../docs/tcgen05_smem.md)，[每 SM 容量边界](../docs/tcgen05_smem_capacity.md) | 无 |
| [study_tcgen05_chain_head.py](study_tcgen05_chain_head.py) | [B 主线逐块交接、跨链装填与 A/B 提前取数](../docs/tcgen05_chain_head.md) | `tmem_private/sweep.csv` |
| [study_ab_operand.py](study_ab_operand.py) | [八流水 A/B 读口、驻留、广播及合并收集器](../docs/ab_operand_reuse.md) | 无 |
| [study_ab_local.py](study_ab_local.py)、[study_ab_local_compare.py](study_ab_local_compare.py) | [分区 A 本地端口、块缓冲仲裁与返回深度](../docs/ab_local_ports.md) | `ab_operand/sweep.csv` |
| [study_ab_feasibility.py](study_ab_feasibility.py)、[estimate_ab_storage.py](estimate_ab_storage.py) | [A 寄存器、分层仲裁与供数位预算](../docs/ab_feasibility.md) | `ab_local/joint.csv` |
| [study_ab_broadcast.py](study_ab_broadcast.py) | [八流水默认值回放、广播分级缓冲和叶端反压](../docs/ab_broadcast.md) | `ab_feasibility/sweep.csv`、`ab_feasibility/storage.csv` |
| [study_ab_multileaf.py](study_ab_multileaf.py)、[study_ab_complement.py](study_ab_complement.py) | [多端口反压、分叉深度与第三方 TMEM 服务](../docs/ab_multileaf.md) | `ab_broadcast/sweep.csv` |
| [study_ab_shared_leaf.py](study_ab_shared_leaf.py) | [双读共享叶时序等价、物理占用和位预算](../docs/ab_shared_leaf.md) | `ab_broadcast/{sweep,storage}.csv`、`ab_multileaf/{sweep,complement}.csv` |
| [study_ab_shared_tree.py](study_ab_shared_tree.py) | [共享叶直接读指针与 B 中间分支共享](../docs/ab_shared_tree.md) | `ab_shared_leaf/{sweep,storage}.csv` |
| [study_ab_capacity.py](study_ab_capacity.py)、[summarize_ab_capacity.py](summarize_ab_capacity.py)、[check_ab_capacity_limits.py](check_ab_capacity_limits.py) | [A/B 驻留、返回信用、面板复用与容量对照](../docs/ab_capacity.md) | `ab_shared_tree/{sweep,storage}.csv` |
| [study_ab_b_direct.py](study_ab_b_direct.py) | [B 面板直写、标签公布及写口停收对照](../docs/ab_b_direct.md) | `ab_capacity/{sweep,storage}.csv` |
| [study_ab_b_register.py](study_ab_b_register.py) | [B 数据寄存一级、标签并行与串行对照](../docs/ab_b_register.md) | `ab_b_direct/{sweep,storage}.csv` |
| [study_ab_b_rows.py](study_ab_b_rows.py)、[check_ab_b_rows.py](check_ab_b_rows.py) | [B 按行回收、环形与动态分配及额外停收压力](../docs/ab_b_rows.md) | `ab_b_register/{sweep,storage}.csv` |
| [check_ab_frontend_phases.py](check_ab_frontend_phases.py) | [块内授权相位、尾块错峰和 B 四播观测](../docs/ab_frontend_phases.md) | `ab_b_rows/sweep.csv`、Linux GCC Release 构建 |
| [study_ab_issue.py](study_ab_issue.py)、[study_ab_reserved.py](study_ab_reserved.py)、[summarize_ab_issue.py](summarize_ab_issue.py) | [FP16 前端阶段 B 发射粒度与预留信用](../docs/ab_issue.md) | 同阶段 A，另需下列观测表 |
| [check_ab_issue_spread.py](check_ab_issue_spread.py)、[check_ab_reserved_hops.py](check_ab_reserved_hops.py) | [逐流水利用率与缩短一跳的敏感性](../docs/ab_issue.md) | GCC Release 静态 SystemC，临时构建 |
| [study_ab_stripe.py](study_ab_stripe.py)、[summarize_ab_stripe.py](summarize_ab_stripe.py) | [阶段 C 条带交付、A 直填与 B 四播](../docs/ab_stripe.md) | 复用阶段 A 输入，汇总前运行下行两项 |
| [check_ab_stripe_leases.py](check_ab_stripe_leases.py)、[check_ab_stripe_rows.py](check_ab_stripe_rows.py) | [逐块租期和 B 行信用复测](../docs/ab_stripe.md) | GCC Release 静态 SystemC，临时构建，行信用复测需先生成阶段 C 主表 |
| [study_ab_tmem_a.py](study_ab_tmem_a.py)、[summarize_ab_tmem_a.py](summarize_ab_tmem_a.py) | [阶段 D 的 SS 与 TS 对照](../docs/ab_tmem_a.md) | 复用阶段 C 主表，汇总前还需下行三项 |
| [check_ab_tmem_a_order.py](check_ab_tmem_a_order.py)、[check_ab_tmem_a_copy.py](check_ab_tmem_a_copy.py)、[check_ab_tmem_a_limits.py](check_ab_tmem_a_limits.py) | [两侧到达顺序、复制调度与行信用](../docs/ab_tmem_a.md) | GCC Release 静态 SystemC，后两项使用临时构建 |
| [study_ab_transport.py](study_ab_transport.py)、[summarize_ab_transport.py](summarize_ab_transport.py) | [阶段 E 的驻留、A/B 搬入与全量传输](../docs/ab_transport.md) | 依赖阶段 C 主表，复核逐拍轨迹、流量和额外存储 |
| [study_ab_phase.py](study_ab_phase.py)、[summarize_ab_phase.py](summarize_ab_phase.py) | [FP16 前端阶段 A 全局、分区、列组和补发](../docs/ab_phase.md) | `ab_b_rows/{sweep,probe}.csv`、`ab_frontend/observations.csv` |
| [study_tmem_private.py](study_tmem_private.py)、[check_tmem_private_rate.py](check_tmem_private_rate.py) | [八流水单份驻留、写排队、分段转发和整块私有累加](../docs/tmem_private.md) | `tcgen05_coop/candidate.csv` |
| [study_tcgen05_coop.py](study_tcgen05_coop.py)、[check_tcgen05_coop.py](check_tcgen05_coop.py) | [八条 FP16 流水协作、A/B 块复用、双组和第三方 TMEM 对照](../docs/tcgen05_coop.md) | 复核前先运行主扫描 |
| [study_tcgen05_coverage.py](study_tcgen05_coverage.py)、[check_tcgen05_coverage.py](check_tcgen05_coverage.py) | [双流水形状、短链、错峰和第三方 TMEM 验证](../docs/tcgen05_coverage.md) | 无 |
| [study_tcgen05_shared.py](study_tcgen05_shared.py) | [两条实际 MMA 共享 TMEM](../docs/tcgen05_shared.md)，比较容量、端口、启动相位和链依赖 | 无 |
| [study_tcgen05_shape.py](study_tcgen05_shape.py) | [单 CTA FP16 整指令](../docs/tcgen05_shape.md)形状、块上下文、指令槽和 A/B 带宽扫描 | 无 |
| [study_fp16_root9.py](study_fp16_root9.py) | 固定 CPA、根深、C 写口和 TMEM 映射仲裁扫描 | 无 |
| [check_tmem_mapping.py](check_tmem_mapping.py) | 复核长窗口、读写列间距及两拍内随机突发 | `fp16_pipeline/root9/confirmation.csv` |
| [study_fp16_pipeline.py](study_fp16_pipeline.py) | 整条 FP16 流水的发射空槽、资源阈值、C 返回与 TMEM 竞争，支持 `--smoke` | 无 |
| [check_fp16_limits.py](check_fp16_limits.py) | 验证 FP16 资源恢复条件及低带宽与竞争的组合 | 无 |
| [study_fp16_phase4k.py](study_fp16_phase4k.py) | 扫描 814 组时序和资源配置，支持 `--smoke` 短测 | 无 |
| [check_fp16_phase4k.py](check_fp16_phase4k.py) | 复核本次 K 扫描、历史结果及短波形 | `fp16_phase4j/results.json.gz` 和 `fp16_phase4j/windows.json.gz` |
| [study_fp16_phase4k_accuracy.py](study_fp16_phase4k_accuracy.py) | 比较数值精度，单列抵消样本 | `fp16_phase4f/accuracy.csv` |
| [study_fp16_phase4l.py](study_fp16_phase4l.py) | 对比 CSA 实现与 K 的逐请求时序 | `fp16_phase4k/results.json.gz` |
| [study_fp16_phase4m.py](study_fp16_phase4m.py) | 比较双行布局，扫描宽状态槽与帧数 | `fp16_phase4k/results.json.gz` |

## 运行

在仓库根目录使用已构建的 Release 目录。没有历史归档时也可运行 K 的短测或完整扫描。短测不生成归档。

```bash
BUILD=out/build/linux-gcc-release
OUT=$(mktemp -d)
python3 -B scripts/study_fp16_phase4k.py "$BUILD" --smoke --output-dir "$OUT/k"
python3 -B scripts/study_fp16_phase4k.py "$BUILD" --output-dir "$OUT/k"
python3 -B scripts/check_fp16_phase4k.py "$OUT/k" --build-dir "$BUILD"
python3 -B scripts/study_fp16_phase4k_accuracy.py "$BUILD" --output-dir "$OUT/k"
python3 -B scripts/study_fp16_phase4l.py "$BUILD" --output-dir "$OUT/l"
python3 -B scripts/study_fp16_phase4m.py "$BUILD" --output-dir "$OUT/m"
```

K 复核会校验当前源码、脚本和程序指纹，请使用同一版本生成的扫描结果。L 和 M 固定读取表中的 K 归档，临时目录下的新扫描不会替换该基线。

## 共用代码与历史实验

- [common/](common) 提供驻留吞吐测量、数值对照、源码指纹和 CSV 输出。主线脚本不导入历史入口。
- [deprecated/](deprecated) 保留阶段 1 至 4J 的扫描、复核及波形脚本。旧命令在文件名前加上 `deprecated/` 即可，例如 `python3 -B scripts/deprecated/compare_fp16_windows.py "$BUILD" --check`。
