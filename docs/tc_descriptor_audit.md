# sm_100a 单条 MMA 描述符与译码独立审计

2026-12-17，架构 A 为 `/root`，独立审计 A 为 `/root/audit_b200_mac`。本次为实现后的独立复核，基于 `e32dcef` 上的工作树，范围为 `model/fmodel/{include,src,test}/tc_frontend/{descriptor,decoder}`。审计时 `tc_decoder.cpp`、`tc_idesc.cpp`、`tc_smem.cpp`、`tc_zero_mask.cpp` 的 SHA-256 前 12 位依次为 `835dfafb8af6`、`76a34a578ea4`、`04c3c3ffc253`、`6349083ae854`。

**结论为通过，限于单条指令静态译码和本期执行白名单。** 从 [TcInstruction](../model/fmodel/include/tc_frontend/decoder/tc_decoder.hpp) 直接输入寄存器值和指令修饰符，检查 [分类逻辑](../model/fmodel/src/tc_frontend/decoder/tc_decoder.cpp)。未发现能把本期范围外的运算误送执行的反例。可执行范围为单 CTA、普通稠密 FP16 × FP16、FP32 D、SS、K-major 紧排 SW32、D 起始 lane 0 且列号为偶数。要求不转置、不取负、无输出屏蔽、默认 discard 和无 D 缩放效果。显式 `scale_input_d=0` 为恒等缩放。合法的其他组合保留译码，返回 `unsupported`。执行限制属于本工程。

## 对照与反例

按 NVIDIA PTX ISA 9.5 的 [mma](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-mma-instructions-mma)、[mma.sp](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-mma-instructions-mma-sp)、[mma.ws](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-mma-instructions-mma-ws)、[mma.ws.sp](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-mma-instructions-mma-ws-sp) 分别核查操作数。只取目标 sm_100a 支持的组合。

- [表 48](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-matrix-shape) 与[表 51–53](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-instruction-descriptor) 分别限定形状和编码。M64N24 的 i8 单 CTA 可以译码，N40 非法。WS 稠密可以取 N256，WS 稀疏不行。块缩放双 CTA M128 仅允许稠密。翻转保留位、其他目标专属的 K 位、scale A 布局位或 MXF4 稀疏版本位均被拒绝。
- [表 49–50](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-shared-memory-descriptor) 中 SMEM 的地址单位为 16 B。执行配置另要求 256 B 模式边界、leading 16 B、stride 256 B 和 offset 0。手拼 `0xc000401000010000` 对应基址零。按[表 62–65](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-transpose-and-negate-operations)，TF32 转置须使用 128 B、原子粒度 32 B 的模式，8 位 B 转置时 N 步长须增至每 CTA 16。TS 的 A 转置非法。
- 按 [TMEM 布局](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-data-path-layout-organization)，C、F 半宽布局允许起始 lane 16，TS A、D 与稀疏元数据必须同侧。其他布局仅接受 lane 0。D 即使是 FP16 也按每元素一个 32 位字核算。TS A 的 8 列窗口起始 504 恰好容纳，505 越界。M64N64 非 WS 的 D 从列 448 起合法，449 越界，WS 则可从列 480 起。
- 普通非块缩放的输出屏蔽按 CTA 分别占 4 或 8 个字。WS 和块缩放没有此操作数。WS 的 B collector 索引允许 0–3。普通 A 的 `.ashift` 仅允许 TS、M128 或 M256，排除块缩放、fill 和 use。D 的缩放立即数限普通或稀疏 F16/TF32 的 0–15。
- 按[表 68–69 及目标限制](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-mma-scale-valid-vec-size)，MXF4NVF4 须显式指定规模，UE4M3 在此目标仅允许 4X，4X 双 ID 均须为 0。2X 允许 ID 0 或 2。MXF8F6F4 用 1X，可选择四个字节位置。

## 证据

独立探针直接拼接 raw 指令，不调用被审编码器构造输入。先根据 PTX 表列举期望分类，再检查 raw 逐字段保留、合法描述符回编、K、状态及错误码是否一致。下列为检查次数，组间可能重复输入。共 102,232 次，合法 6,177 次，其中 329 次可执行，分类不符 0 次。

| 扫描 | 次数 | 合法 | 可执行 |
|---|---:|---:|---:|
| 7 种 kind × 4 种形式 × SS/TS × 2 个 CTA 规模 × M=0..272 步长 16 × N=0..264 步长 8 | 68,544 | 2,152 | 64 |
| A/B 类型码、D 或 B scale ID、饱和及取负 | 14,336 | 644 | 1 |
| 三种块缩放、稠密与稀疏、双 ID、scale 类型及规模 | 1,152 | 144 | 0 |
| selector、D 缩放、collector、ashift、屏蔽字、转置及 swizzle | 14,410 | 2,608 | 8 |
| 保留位、固定值、目标专属位和 WS 列移位边界 | 1,222 | 83 | 0 |
| TMEM lane 与列、SMEM A/B、D 末端 | 2,568 | 546 | 256 |

另按行号模 8 的后四行交换 K 的上下 8 个元素，独立核算 256 KiB SMEM 共 131,072 个 FP16 地址。结果一一对应，无别名。工作树临时探针可由 `bash out/tc-desc-audit/run` 重跑，使用 GCC C++20 编译当前四份源文件并链接已有 fmodel 库。临时探针在构建目录，不随仓库分发。仓库内的 [descriptor](../model/fmodel/test/tc_frontend/descriptor/) 与 [decoder](../model/fmodel/test/tc_frontend/decoder/) 回归均通过。已有构建的复跑命令为

```bash
ctest --test-dir out/single-main -R 'tc_descriptor_fields|tc_decoder' --output-on-failure
```

## 保留意见与边界

- [表 54](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-zero-column-mask-descriptor) 的 Skip Span、Use Span 描述与示例 2–4 的位串方向相反。实现跟随示例，将 Skip Span 加一作为连续 1 的长度，Use Span 加一作为连续 0 的长度。列移位独立返回。未证明硅上行为，也未从 B 重用最大移位推导额外约束。
- [稀疏布局图 287–292](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-sparse-matrices-sparsity-selector) 对 FP16/TF32 示出 selector 0、1。表 51 字段本身能表示 0–3。实现区分字段可编码与指令可用，拒绝 2、3。M32 WS 缺少独立位置图，沿用同类型规则。FP16 与 BF16 混用且 D 为 FP32 时按 A、B 独立字段归为仅译码，未实测硬件。
- 未验证 PTX 文本解析、ptxas、实机、跨指令 collector 状态、CTA 配对、动态 TMEM 分配、非执行布局全部物理跨度或 cmodel 时序。不能据此推算性能或断言所有 `unsupported` 组合可直接在实机运行。
