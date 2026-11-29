# Confined Spinodal 纯非局部 PINO 的 5% 验收

2026-11-22。冻结的 ETD-PINO 在六个独立 FEM 几何上的相场时空相对
(L_2) 平均 **1.4743%**，最大 **1.9289%**，全部小于 5%。按五个保存时刻
单独比较，最大 **2.2496%**。这沿用先前的等节点相场指标及原物理查询点，
再在几何之间作算术平均。

| 保留几何 | 学习修正 12 步 | ETD2 12 步 | ETD2 60 步 |
|---|---:|---:|---:|
| 1025 | 1.293% | 3.579% | 1.128% |
| 1026 | 1.880% | 3.141% | 1.715% |
| 1027 | 1.341% | 3.545% | 1.198% |
| 1028 | 1.929% | 3.325% | 1.764% |
| 1029 | 1.401% | 3.482% | 1.183% |
| 1030 | 1.003% | 3.501% | 0.892% |
| 平均 | 1.474% | 3.429% | 1.313% |

192 个训练几何的数值轨迹来自同一个非局部图的 Galerkin 投影。
PINO 训练同时使用这些非局部轨迹的短滚动段和非局部指数时间离散残差。
只用 1024、1031 的非局部开发误差选择检查点，在第 500 步达到最低的
开发均值。完整训练执行至 5000 步。冻结记录先写入 SHA-256，再打开
1025–1030 的 FEM 场作验收。FEM 场的调用路径仅存在于独立评分进程。

## 计算成本与方案选择

| 方案 | 步数 | 相场均误差 | GPU 暖推理中位数 |
|---|---:|---:|---:|
| **ETD-PINO** | 12 | **1.474%** | **0.601 ms** |
| 同步长未学习 ETD2 | 12 | 3.429% | 0.492 ms |
| 细步长未学习 ETD2 | 60 | 1.313% | 1.680 ms |

全部使用同一 RTX 5090 D 及同样的五个物理时刻输出。时间包含 GPU 上
模态迭代和这五张场的重建，不包含设备传输、CPU 网格、谱预处理或首次编译。
学习修正用同样的 12 步相对未学习 ETD2 降低 1.95 个百分点，代价约 0.11 ms。
与 60 步相比，学习修正的暖推理约快 2.8 倍，误差高 0.16 个百分点。
新几何的 CPU 输入准备含高精度非局部对照积分，实测单案 7.3–10.7 秒，可以缓存。
统一 padding 下，学习预测的首次 JIT 加输出约 2.50 秒。
训练总耗时 **49.25 秒**，峰值活跃分配 **2.57 GiB**。本轮 192 案输入库从首次
启动到恢复、核查并完成约 **4 分 55 秒**，包含切单元异常恢复。已有 32 GB GPU
足以复现本轮训练和推理。

## 数学与数值核查

采用可见二次核，物理格距 0.005，有限视域 0.008。对切单元沿解析 CAD 交点
分段，积分真实面积和一阶矩。纯流体整格点使用规则面积。由完整方格邻域的
离散二阶矩确定一个全局标量，使张量为 (2I)。该标量保持成对交换的加权
对称性及常数零模。遇到质心落在流体外的切单元，以正面积子格重新积分，
保留几何与积分量。没有删去这些训练几何。

在面积内积下保留 128 个图低模态，并纳入初值的非恒定正交补方向。
模态 (a) 的精确初值和恒定均值共同重建相场。用同一正对称图在两个混合
方程上作 Galerkin 投影，得到离散能量对应的耗散系统。在对角模态坐标，
(dot a=L a+N(a))，其中 (L=Mlambda(eta-epsilon^2lambda))，
(N(a)=-Metalambda U^	op V(arphi+Ua)^3)。网络对 ETD2 的非线性
阶段差给出有界、对模态符号不变的乘子。输出保留同一个初值和面积均值。
两个开发几何的完整图 BDF 与 FEM 分别相差 **0.948%** 和 **1.827%**。
相同图的投影解与完整解相差 **0.083%** 和 **0.044%**，按物理面积归一。
六案学习修正的最大质量漂移低于 (4.4	imes10^{-9})，积分各阶段
自由能均未上升。

独立验收首次执行在 1026 触发质量门槛。对相同模态进行双精度点值重建后，
质量漂移从约 (2.1	imes10^{-7}) 降到 (4	imes10^{-11})，能量保持下降。
最终用 GPU 完整 FP32 点值重建复核相同冻结权重和原有门槛。原失败输出
保留在 `etd-sealed-audit/`。整个模型保持非局部，历史训练预设原位保留。
直接根据几何参数输出全轨迹的对照 MLP，开发原生误差约 35.66%，
保存在 `pino-pilot-s005-d008/`。

## 精确复现

从当前仓库根目录运行。最后一步才从独立 FEM 目录读取参考场。

```bash
cd /root/nonlocal-pinn
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
p=.venv/bin/python
native=/root/autodl-tmp/data/confined_ch2d/operator_geometry_smallscale10_1024_v1
fem=/root/autodl-tmp/data/confined_ch2d/operator_threeway_local_20261114_v2
root=reports/spinodal-etd-pino-reproduction
mkdir "$root"

"$p" -u -m docs.tasks.spinodal_reduced_bank \
  --native "$native" --output "$root/native-bank" --delta .008 --spacing .005 \
  --max-step .02 --rtol 1e-8 --training-count 192 --workers 12 --modes 128 \
  --dictionary-width 20 --snapshots 61 --quadrature-order 24 --seed 42 --development 1024 1031

"$p" -u -m docs.tasks.spinodal_etd_pino \
  --bank "$root/native-bank" --output "$root/model" \
  --width 48 --depth 3 --seed 42 --steps 5000 --batch 4 --stride 5 --unroll 3 \
  --evaluate-every 250 --learning-rate .001 --physics-weight .02

"$p" -m docs.tasks.spinodal_reduced_evaluate prepare \
  --bank "$root/native-bank" --output "$root/holdout-inputs" --workers 6 \
  --indices 1025 1026 1027 1028 1029 1030
"$p" -u -m docs.tasks.spinodal_etd_evaluate \
  --run "$root/model" --checkpoint "$root/model/best-native.eqx" \
  --inputs "$root/holdout-inputs" --fem "$fem" --output "$root/holdout-audit" \
  --indices 1025 1026 1027 1028 1029 1030 --timing-repeats 21

for index in 1024 1031; do
  "$p" -m docs.tasks.spinodal_cartesian_full \
    --native "$native" --output "$root/cartesian-full/$index" --index "$index" \
    --delta .008 --spacing .005 --max-step .01 --rtol 1e-9 --order 24 --audit-ordered
done
```

本次实际记录位于 `reports/spinodal-five-percent-training-feasibility-20261122/`。
其中 `etd-pino-dt025/best-native.eqx` 是冻结检查点。
`etd-sealed-audit-matched-output/report.json` 记录各案逐时、全域和区域误差、
耗时与物理不变量，`source-sha256.txt` 对应冷保存的源码。
[机器可读验收摘要](../../../artifacts/spinodal_etd_pino_fem_qualification.json)。
