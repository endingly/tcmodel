# 单流水 FP16 主线

2026-12-16 · [周期契约](cmodel_timing.md) · [公共入口](../model/cmodel/include/fp16_pipeline.hpp) · [使用示例](../model/cmodel/examples/fp16_study.cpp)

[单流水线硬件模块图及逐拍说明](fp16_lane.md)展示 SM 分区内的 4×2 阵列与 C/D 通路。

[十拍提前发射](tc_ten_cycle.md)已通过周期与数值对照。下文为独立单流水的本地时序，32 路共享调度另见[分区契约](cmodel_timing.md)。

单流水用 `tcmodel::Fp16Pipeline pipe("fp16")`，默认十拍。显式第二参数 `tcmodel::Fp16Finalization::baseline` 选十拍，`tcmodel::Fp16Finalization::cpa_lza` 选[八拍方案 C](dp16_lza.md)。单个请求包含完整 GEMM，内部按 K16 逐步舍入，只有最终 D 对外可见。旧 MmaPipeline、独立 DP16 和 CooperativeMma 已[归档](../.history/deprecated/README.md)。见[功能接口](fmodel.md)、[主线独立审计](stream_audit.md)与[多流水接入分析](single_cooperation.md)。

```text
  行主序 A/B → 驻留 SMEM → 双输入槽（各 1 KiB，先取 B）
                                    ↓
                       4×2 DP16 的 S0～S3（4 拍，八路锁步）
                                    ↓
                        末级 CSA、CPA（各 1 拍）
                                    ↓
                        规格化、根舍入（各 1 拍）
                                    ↓
    TMEM 读 C → 一次性 C 缓冲 ──→ 加法阵列（2 拍）
                                          ↓ 每个 K16
                           512 B 出口 → TMEM → 写确认
```

一份作业独占计算单元，输入尺寸和数值见[功能契约](fmodel.md)。每次处理至多 16×16，按行优先在尾部裁至 8。四行 A 装入 S0 后扫描列对。每批 8 个 DP16 同时处理 128 个乘积。每拍最多请求 32 B 的 SMEM 数据。TMEM 采用[共享流式调度](tmem_stream.md)，八拍版 8 个在途信用对应 3 行 C 数据，十拍版对应 4 行，不保留本地累加器。

## 两种切分的计时与数值

[阵列](../model/cmodel/src/resident_fp16.hpp)在八拍模式下直接把 S3 的六行交给[联合压缩与预测级](../model/cmodel/src/dp16_lza.hpp)。只对合并前的正负候选标记做优先编码，实际符号选择一个位置，下一拍校正最多一位。零和特殊值独立处理。根值与上一步 FP32 的舍入先后顺序不变。十拍路径在独立 S4 将六行压缩为两行。

| 从批次发射沿 t 计 | 取 C | 36 位根进入加法器 | FP32 结果 |
|---|---:|---:|---:|
| 方案 C（八拍） | t+5 | t+6 | t+8 |
| 十拍主线（默认） | t+7 | t+8 | t+10 |

下表从作业接收到最后一次 D 写确认，响应端始终可接收时再过一拍退休。两条路径都按块排空。宿主打包、初始化和末步校验导出不占运行期端口。见[八拍对照](experiments/tmem_bandwidth/single.csv)和[十拍实测](experiments/tmem_bandwidth/single10.csv)。

| 作业 | 方案 C | 十拍基线 |
|---|---:|---:|
| M16N16K16 覆盖 | 70 | 72 |
| M16N16K4096 覆盖 | 12,310 | 12,312 |
| M16N16K4096 加载 C | 12,310 | 12,312 |
| M32N32K2048 覆盖，四块 | 24,664 | 24,672 |

M16N16K4096 从第 25 拍至第 12,296 拍发射 8,192 批。每 32 个连续批次后，两步间有 16 个空拍。按 1.5 GHz、每乘加 2 FLOP 换算，满发 384 GFLOP/s，含末确认十拍 255.50 GFLOP/s、八拍 255.54 GFLOP/s。原先[末步才写回的驻留数据](experiments/dp16_lza/native_c.csv)只可作为不同存储条件下的对照。

八拍与十拍方案均采用 [ASAP7 标准单元库评估物理时序](cmodel_timing.md#物理时序评估基准)。历史 Nangate45 单路映射未达到 1.5 GHz。上述吞吐使用假设频率，尚待 ASAP7 时序验证。

```bash
cmake --build out/single-main --target fp16_study dp16_lza_tests
out/single-main/model/cmodel/fp16_study
out/single-main/model/cmodel/fp16_study --eight
ctest --test-dir out/single-main -R '^(fp16_single(_baseline|_eight)?|dp16_lza)$' --output-on-failure
```

上述路径采用 Release 构建，启用 TCMODEL_BUILD_CMODEL 和 BUILD_TESTING。脚本之外的 C++ 调用方链接 tcmodel::cmodel。测试覆盖非法输入、重复标签、忙时持续请求、输出反压、在途复位、满容量连续作业、非均匀初始值、舍入边界、特殊值和混合边块。

历史测试数量及原始审计范围见[交接时的原始报告](../.history/deprecated/docs/single_fp16.md)。
