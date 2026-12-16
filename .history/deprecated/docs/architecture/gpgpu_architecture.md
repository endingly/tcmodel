# 从 B200 平台规格到单 GPU 目标

[参考规格与索引](blackwell_reference.md) · [SM 架构](sm_architecture.md) · [带宽预算](bandwidth_budget.md)

## 先统一峰值的分母

[HGX B200 产品表及脚注 2](https://www.nvidia.com/en-us/data-center/hgx/)列出 8 GPU 平台的稀疏规格，并注明相应稠密值减半。下表按平台等分，只做量级核算。FP16 和 BF16 是同一项的两种精度选择。

| 项目 | Published，8 GPU HGX B200 | Derived，单 GPU 稠密算力或链路带宽 |
|---|---:|---:|
| FP16 或 BF16 Tensor Core | 36 PFLOP/s，稀疏 | 2.25 PFLOP/s |
| TF32 Tensor Core | 18 PFLOP/s，稀疏 | 1.125 PFLOP/s |
| FP8 或 FP6 Tensor Core | 72 PFLOP/s，稀疏 | 4.5 PFLOP/s |
| NVLink | 合计 14.4 TB/s | 每 GPU 1.8 TB/s，链路标称值，与矩阵精度无关 |

[DGX B200 规格](https://www.nvidia.com/en-us/data-center/dgx-b200/)和[系统手册](https://docs.nvidia.com/dgx/dgxb200-user-guide/introduction-to-dgxb200.html)给出 8 GPU 合计 1,440 GB、64 TB/s HBM3e。Derived 单 GPU 平均 180 GB、8 TB/s。与 [B200 调优指南](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html#memory-system)的 180 GB 上限相符。HGX 和 DGX 的数字在此分别取自计算与内存规格，未把它们当作同一台机器的同步实测值。

## 系统边界

下列为 Assumed 的功能划分。方框表示需要定义和验证的接口，实际 GPC、TPC 数量以及路由连接保持开放。

```text
主机与工作提交 ── GPU 工作分发 ── GPC / TPC ── SM 与 CTA 集群
                                              │
                                         片上互连
                                     ┌────────┴────────┐
                                  L2 与内存分区       跨裸片路径
                                     │
                               内存控制器 / HBM
```

| 子系统 | 架构师需要交付的约束 | 后续可验证指标 |
|---|---|---|
| 工作分发、GPC、TPC | 启用 SM 数、CTA 与 cluster 放置、资源不足时的准入 | 活跃 SM、空闲原因、尾批负载不均 |
| SM | 每种数据类型的运算量、发射和访存预算 | FLOP/SM/拍、每条指令的 SMEM 与 TMEM 字节数 |
| 片上互连、跨裸片路径 | 端点、请求和响应流量、队列与反压 | 本地与远端比例、双向有效吞吐、排队延迟 |
| L2、HBM | 请求粒度、复用、命中率与读写比例 | 有效字节、实际传输字节、带宽利用率 |
| GPU 间通信 | NVLink 端点与集合通信工作量 | 有效负载带宽、计算与通信重叠率 |

当前仓库只对 SM 内部分矩阵运算路径做周期研究。以上整卡模块是接口清单，尚无整卡模拟结果。

## 反推每 SM 的工作量

Derived 公式为 `P_GPU = S × f × F × u`。S 为启用 SM 数，f 为 Hz，F 为每 SM 每拍稠密 FLOP 上限，u 为有效利用率。峰值核算时 u 取 1。

- 以 [148 个启用 SM](https://developer.nvidia.com/blog/?p=110639)等分 2.25 PFLOP/s，得到约 15.20 TFLOP/s/SM。这仍然沿用产品标称性能的频率条件。
- 工程假设 1.5 GHz，若每 SM 有四条现有流水，F 为 1,024。即使全部满发，148 个 SM 也只有 **227.328 TFLOP/s**。与产品峰值的差异同时受频率和每拍工作量影响。等频比较见[计算阵列预算](tensor_core_architecture.md)。
- 2.25 PFLOP/s 除以 8 TB/s 得到 281.25 FLOP/B。单 GPU 若希望接近该计算峰值，HBM 口至少要有这一算术强度。实际可用带宽更低时，要求更高。SMEM 重读不等于 HBM 重读。

对标报告应同时列稠密度、输入和累加精度、启用 SM、频率、数据所在层级及计时窗口。未建模的外部环节单独标注，不能把驻留结果直接外推为端到端 GEMM 实测。
