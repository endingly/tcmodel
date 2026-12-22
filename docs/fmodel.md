# FP16 功能模型

[数值原理索引](math/README.md) · [指令与参考边界](math/representation/contract.md) · [兼容根](math/finalization/compatibility.md)

[公共接口](../model/fmodel/include/fmodel.hpp) · [实现](../model/fmodel/src/fmodel.cpp) · [功能存储](../model/fmodel/include/tmem.hpp) · [周期契约](cmodel_timing.md)

多精度研究入口见[稠密 MMA 单输出数值契约](multiprecision_dot.md)。下文保留 FP16 矩阵主线及其分步舍入规则。

`tcmodel::evaluate_fp16(shape, a, b, c, mode)` 接收完整行主序矩阵，返回行主序 FP32 位编码。A 为 M×K，B 为 K×N，元素是 FP16 原始 16 位。默认 accumulate 要求 M×N 个 FP32 初始值，overwrite 要求 C 为空。M、N 各取 8、16、24、32，K 是正的 16 倍数，2K(M+N) 不超过 256 KiB。可先用 `valid_fp16_operands` 检查。非法输入抛出 `std::invalid_argument`。

对每个输出坐标依次计算 K16 步，直接用整数求 16 个乘积之和。每一步先按最近偶数舍入至 36 位根（符号 1、指数 8、尾数 27，正常数含隐藏位共 28 位有效数），再与初值或上一步 FP32 精确相加并按最近偶数舍入至 FP32。覆盖首步直接把根舍入至 FP32，保留全负零点积的负号。分步舍入是可观察的数值约束。例如三步根依次为 2²⁴、1、−2²⁴ 时，覆盖结果为零。

保留次正规数。NaN、零乘无穷以及正负无穷抵消均产生规范 NaN，FP32 编码为 `0x7fc00000`。有限非零值精确抵消得到正零。fmodel 独立于 SystemC、批次顺序与队列状态。周期模型调用同一根值与 FP32 的加法语义，根值生成由各路径实现。SoftFloat 对照覆盖基本转换、乘法及 FP32 加法，另见[独立整作业审计](single_migration_audit.md)。

旧通用功能接口和研究配置可在[历史模型](../.history/deprecated/docs/fmodel.md)中查阅。

## TMEM 功能接口

[TmemStorage](../model/fmodel/include/tmem.hpp)保存 128 lane × 512 列的 32 位原始值。整列分配以 32 列为最小单位，列数为 2 的幂。句柄包含所有者和代次，释放或复位后失效。半 lane 分配是旧研究扩展，显式 warp 搬运拒绝这种句柄。

[方案 D](tmem_pair64.md)增加 `TmemStorage::read_pair` 和 `write_pair`，与逐字接口共用同一份数据。基址须为合法偶列，低 32 位对应偶列，高 32 位对应同一 lane 的下一列。写掩码 1、2、3 分别选择低半字、高半字和两者，未选部分保持。端口、合并、提交及轮转仅存在于 cmodel。

- `mma_fp16_k16` 从指定布局读 C，经上述单步 FP16 数值路径将 D 写回原址。覆盖模式不读 C，支持原小形状和完整 M64/128、N8～256 步长 8。A、B 均为本步 K16 的行主序输入。调用方提供 TmemLayout，列偏移相对分配基址。M64 使用 half_lanes 时，first_lane 取 0 或 16 以选择各分区的低或高 16 行。未启用时按连续行映射。M128 使用完整 128 行。未使用的 lane 与列保持原值。
- `load_warp` 和 `store_warp` 支持非打包 `.32x32b.xN`，N 为 1～128 的 2 的幂。`TmemWarpFragment{warp,offset,count}` 的 warp 为 warpgroup 内 0～3，offset 从分配的首列起算。寄存器数组下标为 `32 * 寄存器序号 + 线程号`。地址由高 16 位 lane 和低 16 位列构成。
- 该接口没有 SystemC 状态，运行中的时序访问必须使用[周期通道](cmodel_timing.md)。模型清零仅为复现实验，软件不可假定分配后数据已初始化。

## 单 SM 的大形状功能入口

`valid_fp16_sm_operands` 和 `evaluate_fp16_sm` 支持 M64/128、N8～256 步长 8、K16 整数倍的驻留指令链。使用与小形状相同的 SMEM 上限和逐步舍入，独立按全矩阵坐标求值。外部 shape.k 表示整链长度，单条 K 固定为 16。原先小形状接口的范围保持不变。配套的[单 SM 周期模型](cmodel_timing.md)仅接受 SS、单 CTA。两个功能接口的末参数 `OperandSource` 默认为 smem，A+B 合计不超过 256 KiB。功能参考仍支持[历史 TS 对照](sm_reuse.md)。指定 tmem 时，只有 B 计入 SMEM。A 与 C/D 分别按 K/2 和 N 向上取二次幂，每份至少 32 列，总计不超过 TMEM 的 512 列。copy_to_tmem 未实现。功能模型按完整逻辑坐标求值，无需配置切分或供数策略。

`TmemStorage::mma_fp16_chain(h, layout, k, a, b, mode)` 是同址 SS 链的存储参考。传入整列句柄、相对列偏移和完整行主序 A/B。M128 使用全行，M64 设置 `half_lanes=true`，两者从 lane 0 开始。先校验整链尺寸、句柄和布局，再按步抽取 A 的 16 列及 B 的 16 行，逐次调用 `mma_fp16_k16`。首步可覆盖，后续均从原址读回。高半区、邻列与其他分配保持原值。功能模型不模拟列对握手，跨步重叠由周期模型实现。直接调用 `evaluate_fp16_sm` 仍可获得独立于存储布局的整矩阵参考。

## tcgen05 指令与描述符

查阅[Blackwell 的 CUDA Core 与 Tensor Core 数据类型、累加器及指令形状](../.history/deprecated/docs/tcgen05_fp16_shapes.md)时，请区分 PTX 允许的组合、本模型可译码的描述符和当前可执行的稠密 FP16 SS 子集。

[无状态译码接口](../model/fmodel/include/tc_frontend/decoder/tc_decoder.hpp)面向 sm_100a，输入为寄存器值和指令修饰符组成的 `TcInstruction`。按照 [PTX ISA 9.5 的矩阵描述符](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-matrix-descriptors)及 [MMA 语法](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-mma-instructions)实现，覆盖普通、稀疏、`.ws` 和 `.ws.sp`，包括 SS/TS、CTA 组、collector、ashift、禁写掩码、输入 D、缩放因子及稀疏元数据操作数。模型接收结构化指令，不解析 PTX 文本。

| 字段 | 接口和语义 |
|---|---|
| 64 bit SMEM | [TcSmemDescriptor](../model/fmodel/include/tc_frontend/descriptor/tc_smem.hpp) 以字节表达基址、leading 和 stride，检查 16 B 编码单位、固定值和保留位 |
| 32 bit idesc | [TcInstructionDescriptor](../model/fmodel/include/tc_frontend/descriptor/tc_idesc.hpp) 由操作码指定 kind。表 51 的 f16、tf32、f8f6f4、i8，表 52 的 mxf8f6f4，表 53 的 mxf4、mxf4nvf4。K 按目标和稀疏位推导 |
| 64 bit 零列掩码 | [TcZeroMaskDescriptor](../model/fmodel/include/tc_frontend/descriptor/tc_zero_mask.hpp) 按 M 切成 1、2 或 4 个子掩码。[表 54](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-zero-column-mask-descriptor) 的 Skip/Use 文字与例 2～4 相反。模型采用示例，将 skip_span+1 作为连续 1 的长度，use_span+1 作为连续 0 的长度。列移位独立处理 |
| TMEM | D、TS 的 A、元数据及缩放因子沿用 [TmemAddress](../model/fmodel/include/tmem.hpp)，保留原始编码和解码结果 |

单字段 `encode/decode` 对非法字段抛出异常。整条 `decode_tc_instruction` 返回 `illegal` 与原因、`unsupported` 或 `executable`。只校验静态字段与已建模的组合约束。非执行布局未穷尽跨度校验，跨指令 collector、CTA 配对、句柄生命周期及存储驻留由上层负责。

默认[周期执行端](tc_frontend.md)支持单 CTA、非稀疏、非 WS 的 K16 FP16 SS、FP32 D，A/B 采用紧排 K-major SW32，256 B 对齐。D 从 lane 0 的偶列开始，不支持转置、取负、非零禁写掩码、collector 留存或非零输入缩放。可用 `make_fp16_ss` 构造，`enable_input_d=false` 对应覆盖。A 的行和 B 的列各占 32 B，`fp16_sw32_address` 返回绝对字节地址。地址位 7 异或到位 4。默认能力集对其他合法形式只保留译码信息。

[十二拍能力集](../.history/dp16/docs/dp16_early12.md)用 `decode_tc_early12` 选择无缩放执行范围。[MX32 能力集](../.history/dp16/docs/dp16_mx32.md)用 `decode_tc_mx32` 另放行单 CTA、M128、稠密 SS 的 mxf8f6f4、K32、单块 UE8M0、FP32 C/D。[尺度布局](../model/fmodel/include/tensor_core/scale_feed/tc_scale_layout.hpp)给出副本坐标与字节选择。数值参考仍由 `evaluate_tc_dot` 对各项显式乘尺度，独立于周期模型的指数预加。[MX64 能力集](../.history/dp16/docs/dp16_mx64.md)用 `decode_tc_mx64` 另放行 mxf4、mxf4nvf4 的 K64 双 block32 UE8M0，FP32 C/D。每个逻辑点积依次给出两对尺度，精确参考最终只舍入一次。

[R78 能力集](../.history/dp16/docs/dp16_r78_sm.md)用 `decode_tc_r78` 增加 mxf4nvf4、K64 的四块 UE8M0，限定 block16 或 x4，双侧 ID 为 0。四块 UE4M3 有[独立数学对照](math/four-block/ue4-grid.md)，在该能力集仍为 unsupported。独立的 [D.2-A 能力集](../.history/dp16/docs/dp16_ue4_sm.md)用 `decode_tc_ue4` 增加同形四块 UE4M3，不改变其他入口。填充位属于实际尺度字内容，由取数时的字节提取及功能参考检查，不能由指令描述符预判。

[字段测试](../model/fmodel/test/tc_frontend/descriptor/descriptor_tests.cpp)与[指令矩阵](../model/fmodel/test/tc_frontend/decoder/tc_decoder_tests.cpp)覆盖固定位编码、七类 kind 的形式组合、执行形状及非法字段反例。fmodel 可关闭 cmodel 独立构建。
