# 单 CTA FP16 的 SMEM 布局与读序实验

2026-12-15 · [独立审计](tcgen05_smem_audit.md) · [短筛](experiments/tcgen05_smem/screen.csv) · [长链](experiments/tcgen05_smem/long.csv) · [读宽扫描](experiments/tcgen05_smem/widths.csv)

**每侧 512 bit、每 DP 35 帧、A/B 均为 K-major，按物理升序读即可追平原有单侧 383.81 GFLOP/s 的退休吞吐。** 交错布局和 32 B swizzle 都达到这一结果。

本轮承接[供给压力实验](tcgen05_pressure.md)。目标是在双 M128N256K16 流水中，检验每侧 512 bit 读取接口能否达到原有 1024 bit 接口的吞吐。默认仍为 `k_slice` 和物理地址升序。TMEM 固定为每 SM 256 KiB，SMEM 保持每侧 64 KiB。后续[容量实验](tcgen05_smem_capacity.md)已将研究默认值改为每 SM 256 KiB，本页保留原容量对照。

## 地址和取数由谁决定

- 软件或编译器选择 A、B 的主维、驻留位置和 swizzle 模式。硬件按约定布局访问。实验的[功能映射](../model/fmodel/src/smem.cpp)实现矩阵驻留后的字节地址。[控制器](../model/cmodel/src/tcgen05_controller.cpp)一次性初始化物理存储，未实现 TMA 搬运时序。
- 每个内部块传递整矩阵的基址和逻辑行列原点，所有块共享同一坐标系。B 的逻辑坐标为列 N 与归约下标 K。对张量取转置布局只改变存储位置，数学语义仍为 A×B。
- [收集器](../model/cmodel/src/operand_collector.cpp)通过同一地址函数为每个 8×8 面板生成物理请求。每侧每拍合计发给 SMEM 的授权上限为 16 个 32 位字，32 个 bank，地址每 4 B 轮换一个 bank。A/B 分别发起请求，SMEM 接入、授权、返回共享读宽。这里的 1R1W 或 1RW 均指 TMEM。
- `sorted` 维持原有物理字节地址升序。两种布局的逻辑读取顺序可能因此不同。`perm` 对排序后 64 个 B 字施加同一个固定置换，同时移动返回路由信息。地址集合、有效数据、A 读序、广播和加法流水不变。这个置换取自此前 `k_slice` 探针，在其他布局上未必仍然优先得到首对列。它是额外的微架构候选。

令 g 和 j 分别为 0～7 的请求组号和组内序号，`perm` 第 8g+j 个请求在 `sorted` 中的下标为

```text
32*(g//4) + 8*((g%2)^1) + 16*(j//4) + 4*((j%4)//2) + 2*((g//2)%2) + j%2
```

## 规范范围

按 [PTX 单 CTA 矩阵规范布局](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-shared-memory-layout-swizzling)和[共享内存描述符](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-shared-memory-descriptor)建模。每个操作数独立选 K-major 或 MN-major，后者的连续维是 A 的 M、B 的 N。后缀 0、32、64、128 分别表示 interleaved 和三种 16 B 原子的 swizzle。SM100 使用相对偏移。主维由指令另行指定。分配完整布局原子，未将相邻 K 步塞进填充空隙。

128 B 宽、32 B 原子的编码 1 单独验证通用置换。对 FP16 的 MN-major，PTX [类型和主维组合表](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-matrix-layout-organization-valid-comb-type-size-majorness-swizzle)排除此模式。对于 K-major，表 65 的概述写法较宽，表 67 没有给出该原子，NVIDIA [CuTe SM100 描述符构造](https://github.com/NVIDIA/cutlass/blob/main/include/cute/arch/mma_sm100_desc.hpp)也明确拒绝它。这里按可构造的规范原子取交集，FP16 不启用编码 1。

| 格式 | 单份 A | 单份 B | 说明 |
|---|---:|---:|---|
| legacy | 4 KiB | 8 KiB | 工程原有 K 分片及内部块组织 |
| k0、k32 | 4 KiB | 8 KiB | K16 恰占 32 B |
| k64 | 8 KiB | 16 KiB | 每行保留 64 B |
| k128 | 16 KiB | 32 KiB | 每行保留 128 B |
| mn0、mn32、mn64、mn128 | 4 KiB | 8 KiB | 本实验 M 和 N 均整除所需分组 |

一份 A+B 超过 32 KiB 时，本侧 64 KiB 存储无法同时容纳两份。列区仍可用，但提前调度和同链交接必须等到 SMEM 空间释放。报告中的容量仅适用于上述布局模板和尺寸。


## 计时和选取规则

每侧沿用 [late 配置](tcgen05_switch.md)，8 个原生 DP16、6 个内部块上下文、2 个整指令槽。两侧同时起跑，每侧一个累加链，均写回 FP32，每侧 C/D 峰值 128 KiB，无第三方访问及输出阻塞。两侧都完成 4 条指令后开始计时，都再完成指定条数后结束计时。窗口外排空并逐项校验结果、标签和资源守恒。A/B 驻留装载、C 初始化、收齐 D 写确认后的只读校验快照不计拍。

按 1.5 GHz 和每乘加 2 FLOP 换算，单侧峰值 384 GFLOP/s。单侧发射率为窗口内有效乘积数乘 3 再除以周期数，退休率为退休指令数乘 1,572,864 再除以周期数。窗口两端在途的工作量可能略有差别。CSV 中 `issue0`、`retire0` 表示第 0 侧，去掉数字后表示双侧之和。以下吞吐表以退休率为主。

[短筛](experiments/tcgen05_smem/screen.csv)固定 1R1W、16 字/拍，4 步链、窗口 4 条。64 种标准组合和一组 legacy 分别测两种读序和两档帧数，共 260 组。每种读序和帧数按双侧发射、退休从高到低排列，再按 A+B 字节、两侧缺数次数、布局名称升序选一组标准组合。四个候选均选中 k32/k32。[长链](experiments/tcgen05_smem/long.csv)对它和 legacy 各测两种 TMEM 端口、四种策略及 32 字基准，16 步链、窗口 16 条，共 20 组。

## 哪些布局可省去 B 重排

下表为 35 帧、升序读、短筛第 0 侧退休 GFLOP/s。行是 A，列是 B。

| A ＼ B | k0 | k32 | k64 | k128 | mn0 | mn32 | mn64 | mn128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| k0 | 383.25 | 383.25 | 340.80 | 303.94 | 340.78 | 322.70 | 341.96 | 353.87 |
| k32 | 383.25 | 383.25 | 340.80 | 303.94 | 340.78 | 322.70 | 341.96 | 353.87 |
| k64 | 340.83 | 340.83 | 383.25 | 314.13 | 340.78 | 353.87 | 345.63 | 350.21 |
| k128 | 306.80 | 306.80 | 322.94 | 362.91 | 322.85 | 332.62 | 346.79 | 345.68 |
| mn0 | 360.79 | 360.79 | 340.80 | 336.73 | 340.78 | 322.70 | 320.24 | 350.52 |
| mn32 | 340.80 | 340.80 | 360.79 | 318.39 | 322.70 | 340.78 | 326.12 | 304.45 |
| mn64 | 350.50 | 350.50 | 360.71 | 334.87 | 331.58 | 327.12 | 347.34 | 336.12 |
| mn128 | 360.77 | 360.77 | 355.47 | 328.09 | 340.83 | 327.20 | 336.17 | 345.29 |

k0/k0、k0/k32、k32/k0、k32/k32 和 k64/k64 并列第一，双侧发射和退休均为 766.5029 GFLOP/s。k64/k64 占用两倍空间。其余四组每份均为 12 KiB，单侧缺数计数依次为 60、58、48、46。**关闭 XOR 的 k0/k0 同样可以达到第一档。** 当 B 只能采用 MN-major 时，读序仍有价值。例如 k32/mn0 从升序的 340.78 提高到固定置换的 383.25。针对不同上游存储约束应分别比较。

## 16 步链复核

下表均为第 0 侧。周期、冲突和缺数列取 1R1W。吞吐单位为 GFLOP/s。

| A/B | 字/拍 | 读序 | 每 DP 帧数 | 周期 | 冲突 | 缺数 | 1R1W 退休 | 1RW 退休 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| legacy | 32 | 升序 | 34 | 65,568 | 131,072 | 48 | 383.8126 | 383.8067 |
| legacy | 16 | 升序 | 34 | 73,758 | 65,528 | 16,450 | 341.1945 | 341.1899 |
| legacy | 16 | 升序 | 35 | 73,758 | 65,520 | 16,448 | 341.1945 | 341.1899 |
| legacy | 16 | 置换 | 34 | 67,615 | 0 | 8,248 | 372.1929 | 372.2315 |
| legacy | 16 | 置换 | 35 | 65,568 | 0 | 60 | 383.8126 | 383.8067 |
| k32/k32 | 16 | 升序 | 34 | 67,615 | 16,392 | 4,140 | 372.1929 | 372.1764 |
| k32/k32 | 16 | 升序 | 35 | 65,568 | 16 | 46 | 383.8126 | 383.8067 |
| k32/k32 | 16 | 置换 | 34 | 67,614 | 0 | 4,140 | 372.1984 | 372.1764 |
| k32/k32 | 16 | 置换 | 35 | 65,568 | 0 | 46 | 383.8126 | 383.8009 |

**在允许选择 K-major 的条件下，优先采用升序读，保留 35 帧作为窄读宽研究配置。** k32/k32 的 1R1W 单侧发射 383.8097，退休 383.8126，双侧退休 767.6252。与 32 字 legacy 相比，计时窗内每侧少发射 64 个乘积，完成的指令数和周期一致。1RW 双侧退休为 767.6135。整个实验保持每 SM 256 KiB TMEM。

单侧每条指令按 8×8 面板重复取数，A 和 B 各 32,768 字。算术下限 4,096 拍要求平均 16 字/拍。受限为 16 字时，legacy 升序实际读取 14.22 字/拍。令 B 的 K 维连续后，收集器按物理升序更早取得同一列所需的 16 个元素。结合帧预算，k32/k32 升序从 34 帧的 15.51 字/拍提高至 35 帧的 15.99 字/拍。每 DP 增加 1 帧对应每侧多 8 个本地帧槽，根表深度仍为 9，A/B 双份峰值仍为 24 KiB。

[SMEM 冲突](../model/cmodel/src/banked_memory.cpp)累计读宽未用尽时仍排队的请求数。[缺数](../model/cmodel/src/operand_collector.cpp)按广播根检查数据未就绪的次数统计，同拍可以多次。两者都不能直接当作停顿拍数。k32/k32 的 34 帧置换把冲突降至 0，缺数仍为 4,140，整窗只缩短一拍。所有这些长链的调度器直接帧信用等待均为 0。帧预算对并行在途工作的影响可由对照观察，细分到哪一拍延误了预取还需要单独追踪。

## 保留 34 帧的代价

补测 72 组。固定物理升序、16 步长链，在 34 帧下逐字扫描 16～32 字/拍，同时重放 35 帧的 16 字配置。以每种 TMEM 端口下首次达到对应 32 字 legacy 退休吞吐为界。

| A/B | 帧数 | 单侧首次追平的读宽 | 1R1W 周期 | 1RW 周期 |
|---|---:|---:|---:|---:|
| k0/k0 | 34 | 20 字，640 bit | 65,568 | 65,569 |
| k32/k32 | 34 | 19 字，608 bit | 65,568 | 65,569 |
| k0/k0、k32/k32 | 35 | 16 字，512 bit | 65,568 | 65,569 |

34 帧下 k0/k0 到 19 字仍只有约 372 GFLOP/s，k32/k32 到 18 字仍在同一档。跨过分界后窗口周期仍有个位数波动。19 字是模型中的吞吐配额。实现时若倾向以 4 字为单位配置接口，20 字可同时覆盖这两种布局。35 帧的优势在于两种布局都可将配额压到算术需求下限。要比较两者的物理代价，还须核算额外帧元数据、地址生成、返回路由及端口布线。

下一步建议先沿用 512 bit、35 帧、升序读，扩大到不同 M/N、短链、错峰与真实第三方流量。若上游允许自由选布局，以 k0/k0 对照 k32/k32。若 B 由上游固定为 MN-major，单列重排和上游转换成本。原有默认值保持不变。

## 复现

[主扫描脚本](../scripts/study_tcgen05_smem.py)记录[源码、二进制和主表指纹](experiments/tcgen05_smem/provenance.json)。以下从仓库根目录执行，使用已有 Release 构建目录。以下按原双流水容量重放，写入临时目录。新版本会附加总容量和分区容量两列，文件指纹随版本变化。

```bash
cmake --build out/fp16_root9/build -j10
ctest --test-dir out/fp16_root9/build -j8 --output-on-failure
python3 scripts/study_tcgen05_smem.py out/fp16_root9/build/model/cmodel/tcgen05_smem_study \
    --smem-kib 128 --jobs 28 --out out/smem/replay
```

[补充读宽扫描](experiments/tcgen05_smem/widths.csv)使用同一版本的程序和统计函数。该表 SHA-256 为 `3040aecc14eb6f45bba3625755b1d531e7bee50c29cf7392f51322bc38cdd8de`。

```bash
PYTHONPATH=scripts python3 - <<'PY'
import json
from concurrent.futures import ThreadPoolExecutor
from study_tcgen05_smem import ROOT, measure, sha, write_csv

folder = ROOT/'out/smem/replay'
exe = ROOT/'out/fp16_root9/build/model/cmodel/tcgen05_smem_study'
expected = json.loads((folder/'provenance.json').read_text())['binary_sha256']
assert sha(exe) == expected
cases = [(fmt, fmt, 'sorted', frames, port, width, 16, 16)
         for fmt in ('k0', 'k32') for port in ('1r1w', '1rw')
         for frames in (34, 35) for width in (range(16, 33) if frames == 34 else (16,))]
with ThreadPoolExecutor(26) as pool:
    rows = list(pool.map(lambda case: measure(exe, case, 128*1024), cases))
assert sha(exe) == expected
write_csv(folder/'widths.csv', rows)
print(sha(folder/'widths.csv'))
PY
```

本次完整回归 231 项通过。定向测试覆盖描述符保留位、非零相位、地址映射、填充后驻留上限、预取复位、混合形状及两种读序。[独立审计](tcgen05_smem_audit.md)另用独立地址公式及长链重放核查。未做 RTL 综合、时序收敛或芯片测量。物理排序、地址生成和置换在模型内不增加流水级，读带宽参数控制逻辑配额，物理 bank 数未减半。
