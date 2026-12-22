# 分块缩放的代数与指令边界

[索引](../README.md) · 适用：工程所选单 CTA 稠密 SS、M128、FP32 C/D。下表是现有 sm_100a 模型的范围，不是从模拟结果推断芯片内部组织。

## 先确定沿 K 的块

令块长为 $L$，块数 $G=K/L$。一个输出点的有限数表达式为：

$$
P_g=\sum_{k=gL}^{(g+1)L-1}A_{mk}B_{kn},\qquad
D_{mn}=\operatorname{RNE}_{32}\left(C_{mn}+\sum_{g=0}^{G-1}P_g S^A_{mg} S^B_{gn}\right).
$$

取负已包括在 A/B 中，覆盖时省去 C。每块沿 K 的两个尺度各自恒定，故在不截断、不提前舍入的前提下，可以先求整数块和再乘尺度。尺度随 m 或 n 改变，同一个 M4N2 也不能共用一个乘积因子。不同块若尺度乘积不同，不能把块和先相加。

例：两块分别为 $1,-1$，两侧尺度乘积分别为 1、2，C 为 3。正确结果 $3+1-2=2$。先把块和并成 0 会得到 3；若每块都加一次 C 则得到 5。

| 指令族与输入 | K / L | 每侧 $G$ | 尺度 | 实现范围 |
|---|---|---:|---|---|
| f8f6f4，包括 E2M1 | 32 / — | 0 | 无 | 无缩放十二拍 |
| mxf8f6f4，包括 E2M1 | 32 / 32 | 1 | UE8M0 | [MX32](single-block.md) |
| mxf4、mxf4nvf4，E2M1 | 64 / 32 | 2 | UE8M0 | [MX64](dual-block.md) |
| mxf4nvf4，E2M1 | 64 / 16 | 4 | UE8M0 | [R78 周期候选](../../../.history/dp16/docs/dp16_r78_sm.md) |
| mxf4nvf4，E2M1 | 64 / 16 | 4 | UE4M3 | [功能参考](ue4m3.md)与 [D.2-A 周期候选](../../../.history/dp16/docs/dp16_ue4_sm.md) |

## 两类“缩放”没有共同的操作数

- `scale_a`、`scale_b` 给出[尺度区域地址](layout.md)，每侧 ID 选字节。功能点积入口接收的是已选出的原始尺度编码，长度恰为 $G$；不能只给一侧或循环复用短向量。
- `scale_input_d` 是旧 D 的移位立即数。它只在本工程允许的 f16、tf32 形式出现，$0\le s\le15$，值为 $C2^{-s}$。它不改变点积，也不代替 A/B 块因子。
- 功能参考逐项乘尺度再精确规约。硬件若把乘尺度移到块和之后，还须证明[特殊值与符号零](../representation/special.md)一致。特别是零尺度，代数上的分配律不能保留被遗忘的零符号。

[操作数合法性](../../../model/fmodel/src/tc_frontend/decoder/tc_decoder.cpp) · [数值行为](../../../model/fmodel/src/tensor_core/dp16/tc_dot.cpp) · [指令与格式依据](../../multiprecision_dot.md)
