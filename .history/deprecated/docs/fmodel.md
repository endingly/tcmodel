# 功能模型数值与阶段契约

## FP16 K16 共享内存寻址

[SMEM 功能接口](../model/fmodel/include/smem.hpp)独立于 SystemC。`SmemDescriptor` 编解码 SM100 相对模式的起始字节地址、LBO、SBO、相位及 swizzle 类型。三个字节地址字段用 16 B 为单位，按 18 位字节地址编码式检查。矩阵主维单独传入。`Fp16SmemLayout` 为完整 K16 操作数生成一个规范描述符和包含行填充的分配尺寸。非 swizzle 模式起点按 16 B 对齐，swizzle 模板采用 128 B 对齐的图样起点。

`fp16_smem_address` 以 (M 或 N 坐标, K 坐标) 计算绝对字节地址。对 interleaved 模板，8×8 的 16 B 向量组在 K 方向的偏移为 128 B，外维的组间偏移为 256 B。对宽度 W 的 16 B 原子 swizzle，K-major 的行距为 W，8 行跨度为 8W。MN-major 每 W/2 个外维元素形成一组，每组含 16 个 W 字节的 K 切片。先计算未置换的相对字节偏移，再按 128 B 行号与图样相位异或低位向量索引，最后加基址。非零相位只计一次。调用方保证坐标位于实际矩阵且有足够分配空间。支持范围与规范来源见[布局实验](tcgen05_smem.md)。

## 单 CTA FP16 整指令

[整指令实验](tcgen05_shape.md)使用 `is_tcgen05_fp16` 校验 M∈{64,128}、N∈{8,16,…,256}、K=16。原有 `evaluate_mma` 维持小块尺寸契约。`evaluate_tcgen05_fp16` 直接遍历完整行列，同时返回精确值和结构值。结构参考复用 deferred 的 8 路分组接口，两组在舍入前精确合并，接 36 位浮点根和 FP32 C。该接口的分组宽度不决定 cmodel 的物理 DP 数。

`evaluate_tmem_tcgen05_fp16` 使用 `tcgen05_layout` 原位更新分配区。M64 每个分区可选低或高半区，M128 使用全部 lane。覆盖模式跳过读 C。分配和时序由调用方管理。

[TMEM 半区分配](tcgen05_residency.md)扩展了功能存储的所有权检查。`TmemAllocator::allocate(columns,owner,true)` 在每个分区同时占用低 16 或高 16 个 lane，返回凭据的 `lanes` 为 `low` 或 `high`。按列号从低到高选择完整的连续区间，同起点优先低半区。省略末参会申请整列，要求低高半区都空闲。调用方使用高半区凭据时将 `first_lane` 置 16。越界批量写在改动第一项前拒绝。释放和复位使旧凭据失效，另一半的占用不会因局部释放而改变。`used_columns()` 统计至少一个半区有占用的列数，`used_bytes()` 与 `TmemAllocation::bytes()` 按实际占用的半区计费。

## 两条路径

每个输出元素计算 `D[i,j] = C[i,j] + Σ A[i,k] B[k,j]`。输入 A／B 是 IEEE binary16 原始编码，C／D 是 binary32 原始编码。

精确路径独立保留每个有限 FP16 乘积的整数尾数和指数，连同 C 精确求和，最后一次按 RNE 舍入到 FP32。内部单位为 `2^-149`，使用五个 64 位字表示 320 位幅度，并单独记录符号。最大有限 FP32 对应的最高有效位下标为 276，K≤64 时的 FP16 乘积总和保留充足余量。运算不使用宿主的 `float`、`double` 或浮点环境。

默认结构路径分为以下阶段。

1. 解码 A、B、C，保留原始位编码、符号、分类、整数尾数和缩放指数。
2. 每对 FP16 整数尾数相乘，保留最多 22 位完整尾数。所有有限非零 FP16 乘积均可被 FP32 精确表示，包括非规格化输入的乘积。
3. 按 K 顺序分组，在每个 DP 内执行相邻项配对的平衡 FP32 加法树，每个加法节点均按 RNE 舍入。
4. 将各组部分和按相同规则继续树归约，最后做一次 FP32 加法加入 C。

这些阶段是可独立调用或追踪的功能操作，不表示固定的硬件流水级。研究模式还可模拟共享指数、截断窗口及延迟舍入。功能模型不描述周期行为，也不声称复现商业 Tensor Core 未公开的内部数值规则。

## 归约树与尾部

DP 宽度为 4、8 或 16，组内树宽固定。跨组树将部分和数量向上补齐至二次幂。补齐位置标记无效：

- 两个有效输入：执行一次 FP32 加法。
- 一个有效输入：直接转发，不执行加法。
- 两个无效输入：输出仍无效，不产生追踪节点。

因此 K 为任意 1～64 均可处理。尾部不会插入额外的正零加法，也不会读取不存在的输入。不同 DP 宽度对齐同一棵全局平衡树，仅改变分组及旁路阶段数量，两条路径各自的最终编码均保持一致。

## 特殊值与舍入

- 每次需要舍入时均使用最近偶数规则；非规格化输入和输出保留，不启用 DAZ／FTZ。
- NaN 结果统一输出正号 quiet NaN `0x7fc00000`，解码记录仍保留原始载荷；不对外暴露浮点异常标志。
- `0×Inf`、含 NaN 的运算和异号无穷相加产生规范 NaN。
- 有限数与无穷相加保留无穷及其符号。RNE 溢出输出带符号无穷。
- 乘积零的符号为输入符号异或。两个负零相加为负零，其他零值相加及非零数精确抵消为正零。
- 精确路径只有在全部乘积项和 C 均为负零时输出负零；存在非零项的精确抵消输出正零。

精确路径和结构路径可能不同。例如四个乘积 `[2^24,1,-2^24,1]` 的精确和为 2，而逐节点 FP32 平衡树为 1。结构功能正确性应对照所选归约结构及其节点数据，而非要求与精确参考逐位相等。

## 阶段追踪

节点按拓扑顺序记录，`id` 等于其在本次追踪数组中的下标，所有 `parents` 均小于当前编号。父节点输出与当前 `inputs` 按顺序对应；解码节点直接引用原始输入，没有父节点。

每个节点包括输出坐标、阶段、操作、可选 K 下标、可选 DP 组号、树层级、父节点、输入和输出位模式。解码与乘法节点还携带各自的完整字段。`forward` 表示无效项旁路，`add` 才表示发生一次舍入的 FP32 加法。

一个长度为 K 的点积含 `2K+1` 个解码节点、K 个乘积节点、K 次有效 FP32 加法（含最后的 C 累加），以及由分组宽度决定的旁路节点。追踪只对应结构路径；精确路径结果单独返回。

## 工程约定

自有 C++ 注释使用中文 Doxygen，标识符和 Doxygen 标签保持原文。公共接口说明位编码、边界、返回值及错误；内部注释说明精度和旁路等不明显的不变量。第三方 SoftFloat 的原始许可证及注释保持上游内容，通过 vcpkg 管理，仅用于测试。

## TMEM 功能契约

[协作前端的 TMEM A 布局](ab_tmem_a.md)使用 `tmem_a_layout(shape, allocation, version)` 与 `pack_tmem_a`。在独立的 32 列分配中，每行 K16 用 8 个 32 位字保存，偶数 K 在低 16 位。不执行数值转换。版本 0、1 的起始偏移分别为 0、8 列。M64 的低高半区由自身凭据指定，M128 用整列。是否仍持有该代次、是否越界由功能存储在实际访问时核对。时序、复制完成和两个版本的复用由 cmodel 管理。

[Global 搬运实验](ab_transport.md)使用 [GlobalMmaImage](../model/fmodel/include/global_memory.hpp) 保存每条命令的外部功能图像。A/B 按已打包的 SMEM 物理字序提供。C 和 D 的向量按逻辑行优先，`element(shape, word)` 将外部扇区字号解码为逻辑下标。一个 128 B 扇区取同列的四组连续 8 行，每个 TMEM 分区一组。M64 上下半区由 TMEM 布局处理。所有搬运按位保留，不改变 FP16 打包、FP32 逐步累加或覆盖写语义。

[TMEM 接口](../model/fmodel/include/tmem.hpp) 随 `tcmodel::fmodel` 导出，关闭 `TCMODEL_BUILD_CMODEL` 后仍可独立使用。所有存储单元保存原始 32 位编码，纯读写保留包括 NaN 载荷在内的全部位。只有执行浮点运算时才应用上面的数值规则。

- `TmemAddress` 使用高 16 位表示 lane，低 16 位表示列。合法范围分别为 0～127 和 0～511。分区号为 lane / 32，分区内 lane 为 lane % 32。
- `TmemAllocator` 以 32 列为粒度，按最低可用基址选择连续的 32、64、128、256 或 512 列。分配覆盖所有 lane。句柄包含所有者、基址、长度和代次。重复释放、越界和过期访问都报错。释放后不保证数据已清零，复位清空存储并使旧凭据失效。
- `TmemLayout` 把行优先矩阵的行映射到从 first_lane 开始的连续 lane，列映射到分配基址加 offset 的连续列。布局与 bank 组织无关。该内部映射用于研究 DP8 子块，不模拟 PTX 的全部矩阵布局。
- `evaluate_mma` 保留原四参数入口，增加显式累加模式。默认 accumulate 保留原有 C 解码及最终加法。overwrite 要求 C 为空，精确求和不包含 C，结构路径直接返回树根，追踪中没有 C 解码或末级 C 加法。无效尾部和负零的处理保持一致。
- `evaluate_tmem_mma` 从指定区域读取累加输入或直接覆盖，返回本步的精确与结构结果，仅将结构结果写回原区域。连续调用即可构成链。下一步的精确参考也以已提交的 FP32 结构结果作为输入，舍入边界在每条指令内保留。

该层没有时钟、bank、队列或端口语义。运行期可见性由[周期模型](cmodel_timing.md)控制。

## DP8 归约研究模式

[阶段 D](fp16_phase4d.md)在 `DotConfig::reduction`、`MmaConfig::reduction` 和 cmodel 的 `DpPipelineConfig::reduction` 共享 `ReductionPolicy`。默认值保持旧的逐节点 FP32 RNE。非默认策略只接受 DP8，仍返回独立的 `exact` 和 `structural`。原有逐节点追踪记录仅能表达 FP16/FP32，非默认策略请求该追踪时抛出异常。

- `guard_bits` 取 0、8、16，部分和宽度分别为 32、40、48 bit。设 g 为扩展位数，有效位数 p = 24 + g。低 32 + g 位依次由符号、8 位偏置指数和 23 + g 位小数组成。隐藏位不入存储。精确乘积的 FP32 位编码左移 g 位即得相应部分和编码。该表示仅用于 FP16 乘积及其和，所有非零有限部分和的绝对值至少为 2⁻⁴⁸。内部 64 位容器仅供仿真。
- `mode=DpReduction::tree` 时每个有效二元节点按 p 位有效数字 RNE，单边旁路。g=0 时等价于原始树。
- `mode=DpReduction::shared` 时，每组最多八个有效乘积选取最大非零绝对值的首位指数 E，公用量化步长 2^(E−p+1)。对每个乘积分别除以该步长后按 RNE 量化为有符号整数，随后整数树精确相加，组根规格化并按 p 位 RNE。单个量化结果含符号最多 p+1 位，八项和最多 p+4 位。无效 lane 不参与选指数或特殊值判断。全负零组保留负零，其余抵消为正零，异号无穷及 NaN 统一为规范 NaN。
- `mode=DpReduction::fixed` 时以 2⁻⁴⁸ 为单位精确表示全部有限 FP16 乘积。对齐后的乘积及三级和分别需要 81/82/83/84 个有符号位，直到 DP8 组根才舍入至 p 位。仿真用 64 位低字和 32 位高字，逐级传递进位并对负值作补码运算。特殊值处理与 shared 相同。
- `mode=DpReduction::raw` 时，`window_bits` 为 25、27 或 30，`align_rounding` 为 `AlignRounding::rtz` 或 `rne`，默认 27 和 RTZ。有限 FP16 的原始指数 r 为 max(编码指数,1)−15。对每个 DP8 取非零乘积最大的 rA+rB 为 R。各乘积除以 2^(R−window_bits)，按幅值截断或最近偶数舍入，恢复符号后整数求和。零与异常值规则同 shared。C++ 构造 40 位部分和时显式设 `guard_bits=8`，例如 `ReductionPolicy{DpReduction::raw, 8, 27, AlignRounding::rtz}`。
- `align_products` 的输入由 `encode_dp_product` 生成。raw 和阶段 K 的 deferred 将符号放在 bit 28，bit 27～22 存乘积整数缩放指数加 48，bit 21～0 存未规格化乘积。偏置指数 62、63 代表无穷、NaN。其他模式沿用扩展后的 FP32 乘积。fmodel 乘法接口仍同时提供 FP32 位型，raw 数据通路只使用乘积的整数、指数和分类字段。
- 四种模式跨组均保持原树序，每一层用 p 位有效数字。最终将未缩窄的根与 FP32 的 C 精确相加后一次舍入至 FP32。覆盖模式直接舍入根并保留零符号。下一条链式指令仍从 FP32 TMEM 开始。扩展位不会跨指令保留。
- `numeric_driver` 的 `policies 8 K C A... B...` 批量接口接收十进制 K 与十六进制位编码。输出依次为精确参考、三档浮点树、三档共享指数和三档组内精确定点的 FP32 结果，各档按 g 递增。独立 Python 测试用以 2⁻⁴⁸ 为单位的整数格点和 Fraction 验证舍入、特殊值与加 C。
- `numeric_driver` 新增 `windows 8 K C A... B...`。输出依次为精确参考、fixed40、shared40，随后按窗口 25、27、30 各输出 RTZ 和 RNE 两个结果。详见[阶段 E](fp16_phase4e.md)。

## 阶段 F 部分和位宽

raw 支持 `guard_bits=0..8` 和 16，tree、fixed、shared 继续支持 0、8、16。有效数字为 24+g 位，存储位数为 32+g。组根、各跨组节点均按该有效精度执行最近偶数舍入。g=0 时组根已经舍入到 FP32，随后按 FP32 加法加入 C。覆盖仍保留零值符号。

`numeric_driver` 的 `widths 8 K C A... B...` 输出单次舍入的数学参考和 raw27 RTZ 的九个 FP32 输出，依次对应 32～40 位部分和。CSA 只改变周期模型中同一批整数的合并方式。fmodel 保留直接整数求和，作为各拓扑共用的位级参考。

## 阶段 K 精确定点与跨组延迟进位

独立 DP8 的数值参考为 `ReductionPolicy{DpReduction::fixed, 0}`。每八个乘积按 2⁻⁴⁸ 格点精确相加，84 位补码足以表示该组总和。组根舍入到 FP32 后，仍按原树序逐级执行 FP32 加法。短流水 raw27 使用与阶段 F 相同的 `ReductionPolicy{DpReduction::raw, 4}`，集中负号修正不改变 RTZ 语义。

跨组延迟进位选择 `ReductionPolicy{DpReduction::deferred, 4}`，仅适用 DP8、K=1～64。最大有限 FP16 乘积小于 2³²，64 个乘积按 2⁻⁴⁸ 缩放后幅度小于 2⁸⁶，故可用有符号 87 位表示。有效乘积跨全部 K 精确相加，仅在全 K 末端按 RNE 形成一个 36 位根（1 位符号、8 位指数、27 位小数，28 位有效数字）。该根与 FP32 C 精确相加后 RNE 至 FP32。覆盖模式直接将根舍入到 FP32。前一步写回的 FP32 作为下一步的 C，额外精度不跨指令保留。

- `structural` 使用上述两次舍入。功能模型直接累加完整乘积，独立于 cmodel 的进位保留状态。`exact` 始终将全部乘积与 C 一起精确累加，最后只进行一次 FP32 舍入。C 可包含 FP32 非规格化数，不能放入乘积的 2⁻⁴⁸ 格点。
- 任何 NaN、零乘无穷、异号无穷相加均产生规范 NaN。全部有效乘积为负零时根为负零，精确抵消为正零。无效 lane 不参与分类或求和。
- `normalize_fixed_sum(low, upper, width, guard_bits)` 将两字拼接后的低 84 或 87 位按二补码解释，以 2⁻⁴⁸ 为单位规格化并执行 RNE。调用方负责特殊值及全负零旁路。两条 Carry-Save 行必须先按目标宽度正确合并，不能各自独立符号扩展后直接相加。
- 例如 `1 + 2⁻²⁸` 在 36 位根上处于中点，RNE 选 1。加入 C=−1 后结构结果为 0，数学参考为 2⁻²⁸。此类 C 抵消与跨组乘积间抵消分开统计。

`numeric_driver` 的 `deferred 8 K C A... B...` 依次输出数学参考、raw27 RTZ 36 位、逐组 fixed FP32 和全 K deferred 36 位的 FP32 位编码。`normalize_fixed W g upper low` 接受十进制位宽与扩展位数、十六进制高低字，输出规格化后的浮点位编码。独立 [Python 参考](../model/fmodel/test/test_oracle.py)覆盖全 K、全部八路符号组合及 84/87 位舍入边界。

复现[精度对照](experiments/fp16_phase4k/accuracy.csv)时将 BUILD 指向已构建 numeric_driver 的目录。

```bash
python3 -B scripts/study_fp16_phase4k_accuracy.py "$BUILD" --output-dir /tmp/tcmodel_phase4k_accuracy
```

[普通输入验收](experiments/fp16_phase4k/accuracy_acceptance.csv)沿用[阶段 F](fp16_phase4f.md)的 K16 分布和 tcgen05 数值模型对照。其他 K 及抵消样本另列，见[分 K 结果](experiments/fp16_phase4k/accuracy_by_k.csv)、[各类最大 ULP 样本](experiments/fp16_phase4k/accuracy_worst.json)与[源码和驱动指纹](experiments/fp16_phase4k/accuracy_provenance.json)。
