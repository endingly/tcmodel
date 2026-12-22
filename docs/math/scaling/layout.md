# 从 TMEM 坐标到每个输出点的尺度

[索引](../README.md) · 适用：单 CTA、M128 的分区本地四副本布局。这里讨论取到的字节是否属于正确的点和块，读服务时间另见[读包模型](service.md)。

## 从批号恢复逻辑坐标

分区 $p=0,\ldots,3$，区内流水 $\ell=0,\ldots,7$，流水内点 $d=0,\ldots,7$。若每步发射 $N/2$ 个列对，第 $b$ 批的步号与列对号分别为 $\lfloor b/(N/2)\rfloor$、$j=b\bmod(N/2)$。本地数据点对应：

$$
m=32p+4\ell+\lfloor d/2\rfloor,\qquad n=2j+(d\bmod2).
$$

A 用 $i=m$，B 用 $i=n$，各自从本步描述符取基列 $c_0$ 和字节选择 ID。块号为 $g$，从 0 开始。按[布局实现](../../../model/fmodel/src/tensor_core/scale_feed/tc_scale_layout.cpp)：

$$
\mathrm{lane}=32p+(i\bmod32),\qquad
\mathrm{column}=c_0+\lfloor i/32\rfloor,\qquad
\mathrm{byte}=\mathrm{ID}+g.
$$

取对应字 $W$ 的 $\lfloor W/2^{8(\mathrm{ID}+g)}\rfloor\bmod256$。两侧 ID 互相独立，1X 允许 0～3，2X 允许 0 或 2，4X 只能为 0。物理副本由分区号选择，不把 D 的列偏移加到尺度地址上。

例：$p=2,\ell=6,d=6,j=64$ 得 $m=91,n=128$。A 取 lane 91、基列加 2；B 取 lane 64、基列加 4。2X 的第二块若 A ID 为 2、B ID 为 0，则分别取字节 3 和 1。若两字都为 `0x12345678`，取得的是 `0x12` 和 `0x56`。

## 复用与代次是数值正确性的条件

首批每条流水取四行 SFA，保持到本步最后一批。每区每批取相邻两列 SFB，广播给八路。两列 B 的尺度来自同一物理列内的相邻 lane；物理 TMEM 的“列对”却是同一 lane 的两个相邻字，不能混为一谈。

一个物理地址可以被下一条命令用不同 ID、不同格式或不同分配代次解释。请求、返回和入口值要与绝对步号、槽代次、分区、A/B 侧、块号一致。原始字缓存、A/B 的指令生命周期和底层 TMEM 授权是不同对象。静态只读实验要求整段已就绪，四副本等值，A、B、D 子区无重叠，owner 和 generation 有效。过期返回不能写入新槽，临时无槽不能当作尺度为 1。

### 同样的四字节布局不等于同样的数值

在 [D.2-A](../../../.history/dp16/docs/dp16_ue4_sm.md) 中，四块 UE4M3 和 UE8M0 的物理读包相同，兼容性比较可以忽略类型，但逐步绑定和算术票据不能忽略。双槽索引为 $s\bmod 2$。只跑两类严格交替，每个槽永远只遇到一种解释；要使两个槽复用时都换型，需要 $s$ 与 $s+2$ 的类型都不同，例如循环 UE8M0、UE4M3、UE4M3、UE8M0。

[手算对照](../../../.history/dp16/model/cmodel/test/sm/ue4/ue4.cpp)：前三步均只有一项 $1\times1$，双侧字节都是 `0x38`。首步覆盖，UE8M0 得 $2^{-71}2^{-71}=2^{-142}$；第二步改 UE4M3，$1+2^{-142}$ 舍到 1；第三步仍为 UE4M3，结果为 2。第四步 UE8M0 的 `0x80/0x7f` 分别表示 2 和 1，乘负一后抵消为正零。若沿用上一次的 UE4M3 解释，A 被当作非法填充，B 被当作 NaN。即便同一物理地址和同一字节，也不能跨类型复用已解码值。

## 有效字节与驻留空间

M128N256 的逻辑尺度为 $G(128+256)$ 字节，分别为 384、768、1,536 B。四副本布局每步占 $4+\lceil N/32\rceil=12$ 个整列，每列 $128\times4=512$ B，共 6 KiB。若 A、B 分别申请最小 32 列整列句柄，则是 32 KiB。不能只用有效字节判断能否共存，也不能把副本数再乘入已经按 128 lane 计算的整列容量。

[设计与布局交叉核对](../../../.history/dp16/docs/dp16_scale_feed.md) · [字段编码](../../../model/fmodel/src/tc_frontend/descriptor/tc_idesc.cpp) · [真实供数器](../../../model/cmodel/src/tensor_core/scale_feed/scale_feed.cpp) · [分配器](../../../model/fmodel/include/tmem.hpp)
