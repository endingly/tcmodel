# 多精度流水线与块缩放：数值原理索引

这里按**数值问题**收录推导，同一原理只维护一处。用下表查一条路径在哪一步改变数值，再按专题阅读公式、边界和反例。功能行为以[点积契约](../multiprecision_dot.md)与 [FP16 契约](../fmodel.md)为准；启动时限见[周期契约](../cmodel_timing.md)，测量和审计见[实验索引](../../.history/dp16/README.md)。

## 从执行路径查原理

各行按引入顺序列出新增能力。候选构建包含前序候选的能力，八拍是独立对照。这里的精度均相对工程参考，并不声明与商用芯片逐位相同。

| 路径 | 计算与舍入边界 | 建议先读 |
|---|---|---|
| 默认十拍、可选八拍 | FP16 K16 整数树精确；先舍到 28 位有效数，再加 C 舍到 FP32 | [精确位宽](reduction/width.md) → [预测与校正](finalization/normalization.md) → [兼容根](finalization/compatibility.md) |
| `TCMODEL_TC_EARLY12` | 无块缩放 60 种算术组合。宽指数 B16 有截断；非兼容浮点路径直接舍到目标格式；整数末端处理 | [对齐](reduction/alignment.md) → [B16](reduction/window.md) → [C 累加](finalization/accumulation.md) |
| `TCMODEL_TC_MX32` | 增加 K32 单块 UE8M0，25 种窄浮点配对 | [尺度入口](scaling/layout.md) → [单块指数修正](scaling/single-block.md) |
| `TCMODEL_TC_MX64` | 增加 K64 两块 UE8M0，两个指令族；只保证目标 FP32 一次舍入语义 | [打包槽](reduction/packed-fp4.md) → [双块 B+](scaling/dual-block.md) |
| `TCMODEL_TC_R78` | K64 四个 block16 UE8M0 与 C 精确合并；[真实 SM](../../.history/dp16/docs/dp16_r78_sm.md) | [位权压缩](four-block/rank.md) → [C 插入](four-block/late-c.md) → [恢复与舍入](four-block/restore.md) → [局部 STA](../../.history/dp16/docs/dp16_r78_hw.md) |
| `TCMODEL_TC_UE4` | 四块 UE4M3，逐指令 FP32 舍入；[同窗换型 SM](../../.history/dp16/docs/dp16_ue4_sm.md) | [有效数与零尺度](scaling/ue4m3.md) → [共用网格](four-block/ue4-grid.md) → [双行与 CPA](four-block/ue4-products.md) → [局部 STA](../../.history/dp16/docs/dp16_ue4_hw.md) |

## 按主题查推导

| 分类 | 独立专题 | 解决的问题 |
|---|---|---|
| 输入与语义 | [点积和指令链](representation/contract.md) | K 的含义、精确参考、C 的语义、跨步舍入 |
| | [位图到整数有效数](representation/formats.md) | 偏置、隐藏位、次正规、TF32 预量化 |
| | [异常、零与符号](representation/special.md) | 哪些标志不能从整数和反推 |
| | [元素装箱和控制压缩](representation/packing.md) | 同一 32 B 向量、分段指数和、寄存信息无损复用 |
| 乘法 | [九子阵列与 B-group](product/multiplier.md) | 11×11、双字节、双窄和四窄如何共享部分积 |
| | [整数符号和溢出](product/integer.md) | 绝对值、负权位偏置、末端饱和与回绕 |
| 对齐与规约 | [位宽和二进制网格](reduction/width.md) | 85 位从何而来，何时全宽不可取 |
| | [细移、粗移和基指数](reduction/alignment.md) | 同一电路怎样实现多种位权 |
| | [动态窗口与量化误差](reduction/window.md) | B16、分带及早期 DP8 窗口的精度区别 |
| | [CSA、符号补偿和 CPA](reduction/csa.md) | 行守恒、Dadda、延迟进位、低位与高位裁剪 |
| | [寄存裁剪与精确分窗](reduction/representation-reuse.md) | 什么时候省略位能无损重建，为什么重放会消耗吞吐 |
| | [逐组舍入与延迟 CPA](reduction/group-order.md) | 树形变化是否会改变结合顺序和最终结果 |
| | [FP4 偏置槽](reduction/packed-fp4.md) | 两块或四块为什么不会互相进位 |
| 规格化与累加 | [前导位置与负数校正](finalization/normalization.md) | 十拍、八拍 LZA 和十二拍 encoded 的区别 |
| | [最近偶数舍入](finalization/rounding.md) | guard、sticky、中点、上下溢、避免双重舍入 |
| | [FP16 兼容根](finalization/compatibility.md) | 哪些路径必须保留 36 位根，哪些绝不能套用 |
| | [晚到 C 的对齐与加减](finalization/accumulation.md) | 10 位指数、87 列 jam、88 位和与目标编码 |
| 尺度入口 | [分块缩放代数](scaling/contract.md) | 何时能先求块和；尺度与旧 D 移位的区别 |
| | [尺度坐标与字节选择](scaling/layout.md) | 物理副本、SFA/SFB、ID、批次一致性 |
| | [读包和服务上限](scaling/service.md) | 为什么是 5/6 包、提前六批，如何折算吞吐 |
| | [K32 单块](scaling/single-block.md) · [K64 双块](scaling/dual-block.md) · [UE4M3](scaling/ue4m3.md) | 各自的可交换操作、位宽和特殊值 |
| 多重抵消 | [固定分段与动态边界](four-block/rank.md) · [C 晚插入](four-block/late-c.md) · [头部恢复](four-block/restore.md) | 不丢借位、残差与最终舍入方向 |
| | [共用移位与双向差](four-block/shared-arithmetic.md) · [分段头部与 sticky](four-block/segmented-head.md) | 五路合并如何使用原算术后端，怎样保留抵消后的低位 |
| | [UE4M3 块乘积与冗余行](four-block/ue4-products.md) | 单行截位的条件、重复高列与公共移位的顺序 |
| 验收 | [误差口径与反例定位](verification.md) | 比哪个参考、哪些差异可接受、哪些必须逐位一致 |

## 读公式的约定

- 位号从 0 起。整数 $X$ 与基指数 $b$ 表示 $X2^b$；$b$ 是最低列位权的指数，不能直接当最高有效位指数或编码指数域。宽度标明是幅值、补码还是含符号的容器。
- `C` 表示本次指令读取的旧 D，`D` 表示本次输出。R 为预约沿，F 为发射沿；S1～S12 的含义随切分而异。局部实现中的符号在各专题重新定义。
- **精确**指变换前后的数学值相同；**舍入等价**只保证目标格式结果相同；**近似**可能改变结果；**数学样机**不代表已实现相应硬件。对照中出现的旧编码不自动成为新路线的接口要求。

维护时遵循[数值原理归档规则](../../.agent/numerical-principles.md)和[公式渲染规则](../../.agent/markdown-math.md)。
