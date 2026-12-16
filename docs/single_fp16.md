# 单流水 FP16 主线

2026-12-16 · [周期契约](cmodel_timing.md) · [公共入口](../model/cmodel/include/fp16_pipeline.hpp) · [使用示例](../model/cmodel/examples/fp16_study.cpp)

单流水用 `tcmodel::Fp16Pipeline pipe("fp16")`，默认采用[方案 C](dp16_lza.md)。原十拍路径用 `tcmodel::Fp16Pipeline pipe("fp16", tcmodel::Fp16Finalization::baseline)`。单个请求包含完整 GEMM，内部按 K16 逐步舍入，只有最终 D 对外可见。旧 MmaPipeline、独立 DP16 和 CooperativeMma 已[归档](../.history/deprecated/README.md)。见[功能接口](fmodel.md)、[迁移独立审计](single_migration_audit.md)与[多流水接入分析](single_cooperation.md)。

```text
  行主序 A/B → 驻留 SMEM → 双输入槽（各 1 KiB，先取 B）
                                    ↓
                       4×2 DP16 的 S0～S3（4 拍，八路锁步）
                                    ↓
                        末级 CSA、CPA 与 LZA（1 拍）
                                    ↓
                        规格化、校正与根舍入（1 拍）
                                    ↓
  可选初始 C → 本地 FP32 累加器 ──→ 加法阵列（2 拍）
                 1 KiB  ↑                 │
                        └──── 中间步 ─────┤
                                          ↓ 末步
                           512 B 出口 → TMEM → 写确认 → 响应
```

一份作业独占计算单元。M、N 各为 8、16、24 或 32，K 为正的 16 倍数，要求 $2K(M+N)\leq 262144$ 字节。每次处理至多 16×16，按行优先在尾部裁至 8。只接受 SMEM 来源的 A。四行 A 装入 S0 后扫描所有列对，满宽时可用八批。每次启动六个向量，八路同时处理 128 个乘积。每拍最多请求 32 B 的 SMEM 数据。使用 32 bank 的独占 TMEM 分区，XOR(2)、1R1W。初始 C 若存在，先读入该块所有元素。入口预留末步出口位置，内部无阻塞。每批从发射到 FP32 结果严格八拍，整个作业还包括装填、跨块排空和写确认。

## 方案 C 的计时与数值

[阵列](../model/cmodel/src/resident_fp16.hpp)直接把 S3 的六行交给[联合压缩与预测级](../model/cmodel/src/dp16_lza.hpp)。只对合并前的正负候选标记做优先编码，实际符号选择一个位置，下一拍校正最多一位。零和特殊值独立处理。根值与上一步 FP32 的舍入先后顺序不变。十拍路径在独立 S4 将六行压缩为两行。

| 从批次发射沿 t 计 | 读本地累加器 | 36 位根进入加法器 | FP32 结果 |
|---|---:|---:|---:|
| 方案 C（默认） | t+5 | t+6 | t+8 |
| 十拍基线 | t+7 | t+8 | t+10 |

下表从作业接收到最后一次 D 写确认，响应端始终可接收时再过一拍退休。两条路径都按块排空。宿主打包、初始化和末步校验导出不占运行期端口。见[默认实测](experiments/dp16_lza/native_c.csv)和[十拍对照](experiments/dp16_lza/native_baseline.csv)。

| 作业 | 方案 C | 十拍基线 |
|---|---:|---:|
| M16N16K16 覆盖 | 70 | 72 |
| M16N16K4096 覆盖 | 8,230 | 8,232 |
| M16N16K4096 加载 C | 8,243 | 8,245 |
| M32N32K2048 覆盖，四块 | 16,536 | 16,544 |

M16N16K4096 覆盖从第 25 拍至第 8,216 拍连续发射 8,192 批，按 1.5 GHz、每乘加 2 FLOP 换算，发射和含写确认速率分别为 384 和 382.23 GFLOP/s。缩短两拍主要减少块尾排空。采用方案 C 是为建模减少宽寄存器的架构。45 nm 单路映射未满足该频率，周期仿真通过不代表物理时序收敛。

```bash
cmake --build out/single-main --target fp16_study dp16_lza_tests
out/single-main/model/cmodel/fp16_study
out/single-main/model/cmodel/fp16_study --baseline
ctest --test-dir out/single-main -R '^(fp16_single(_baseline)?|dp16_lza)$' --output-on-failure
```

上述路径采用 Release 构建，启用 TCMODEL_BUILD_CMODEL 和 BUILD_TESTING。脚本之外的 C++ 调用方链接 tcmodel::cmodel。测试覆盖非法输入、重复标签、忙时持续请求、输出反压、在途复位、满容量连续作业、非均匀初始值、舍入边界、特殊值和混合边块。

历史测试数量及原始审计范围见[交接时的原始报告](../.history/deprecated/docs/single_fp16.md)。
