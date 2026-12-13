# PedROAM 惯性里程计使用指南

[统一入口](../scripts/run_baselines.py) 使用两套预训练权重，在相同的六轴 IMU 输入上运行 RoNIN O2 和 TLIO O2 + EKF。程序先保存局部轨迹，再用参考位置做一次初始对齐和评估。模型不会在 PedROAM 上训练或微调。

## 运行与输出保护

从 EqNIO 仓库根目录执行。按 [README](../README.md) 安装依赖，将两套权重解压到仓库内的 `checkpoints/Ronin_o2/` 和 `checkpoints/TLIO_o2/`。脚本根据自身位置查找默认权重，运行时无需 PDR。将 `DATA_ROOT` 设为包含 `recordings/` 的目录。下面的预检只核对路径和文件是否存在。单条试跑将中间文件和结果都写在仓库内。

```bash
conda activate eqnio
export DATA_ROOT=/path/to/PedROAM
python -B scripts/run_baselines.py --data-root "$DATA_ROOT" --dry-run

# 0423-PM-2026/P02 的前 180 秒
bash scripts/run_baseline_example.sh both ./outputs/example-results
```

没有 CUDA 时，在样例命令前加 `CPU=1`。直接调用 Python 入口时传入 `--cpu`。样例脚本也支持 `DATA_ROOT`、`CHECKPOINT_ROOT`、`PYTHON_BIN`、`TEST_NAME` 环境变量。

### 正式批次

以下命令对所有匹配的录制运行两个模型，用同一个实验名保存逐条结果。每次使用新的实验名和工作目录。

```bash
test_name="eqnio-$(date +%Y%m%d-%H%M%S)"
work="./outputs/baseline-work/$test_name"
python -B scripts/run_baselines.py --data-root "$DATA_ROOT" \
  --test-name "$test_name" --work-root "$work"
```

| 参数 | 含义 |
|---|---|
| `--model ronin`、`tlio` 或 `both` | 默认运行两种方法 |
| `--session 0423-PM-2026 --person P02` | 只处理指定的场次和行人 |
| `--max-seconds 180` | 从 IMU 共同区间起点截断，包含姿态预热和初始化时间 |
| `--workers 1` | TLIO 并行处理的录制数，默认 4 |
| `--checkpoint-root` | 两个模型目录的共同父目录，默认使用仓库内的 `checkpoints/` |
| `--initialization-distance-m 10` | 两个模型与评估共用的初始化累计距离，单位为米 |
| `--test-name` | 每条结果的实验名，省略时自动生成 |
| `--out-root` | 正式结果基目录，默认 `<data-root>/results`。试跑时请指定仓库内 `outputs/` 下的独立目录 |
| `--work-root` | 尚不存在的工作目录，默认 `outputs/baseline-work/<实验名>/<时间戳>` |

工作目录必须位于数据集和权重目录之外，且与结果基目录互不包含。在数据集内只允许向 `results/` 写正式结果。同名实验不会被覆盖。全部阶段成功后才开始按记录归档。中途失败请检查工作目录的 `run.json` 和 `logs/`，逐条结果应以 `run.json` 中的 `completed` 状态为准。

### 迁移与留档

Git 忽略 `checkpoints/` 和 `outputs/`。迁移到新机器时，随代码复制 `checkpoints/` 或按 README 重新下载权重。直接调用底层脚本时，RoNIN 的 `--checkpoint-root` 指向包含 `Ronin_o2/` 的目录，TLIO 的同名参数指向含 `parameters.json` 的 `TLIO_o2/` 目录。

本地历史汇总保存在 `outputs/archive/`，推理无需读取它。历史清单保留原始运行路径。清理临时输出时请保留这份归档，或先单独备份。可在归档目录运行 `sha256sum -c SHA256SUMS` 验证完整性。

## 输入数据

`--data-root` 对应下图的 PedROAM 层级。

```text
PedROAM/
└── recordings/
    └── 0423-PM-2026/                 # --session
        ├── phones/
        │   └── P02/                 # --person，沿用脚本中的记录编号名称
        │       └── sensorlogger/
        │           ├── Gyroscope.csv
        │           └── TotalAcceleration.csv
        └── reference/
            └── P02/
                └── trajectory-gt.csv
```

### IMU 输入契约

| 文件 | 必需列 | 单位和含义 |
| --- | --- | --- |
| `Gyroscope.csv` | `time,x,y,z` | 已标定角速度，rad/s |
| `TotalAcceleration.csv` | `time,x,y,z` | 含重力的加速度，m/s² |

- `time` 是整数 Unix epoch **纳秒**时间戳，不是秒或相对时间。
- 每个文件内部时间戳必须严格递增，XYZ 必须是有限值。处理区间内大于 100 ms 的 IMU 缺口会使该记录失败。
- 按列名读取 XYZ，文件实际列顺序可以是 `time,seconds_elapsed,z,y,x`；额外列不参与推理。
- 两个传感器必须使用同一设备轴系和时间基准。脚本不自动识别轴交换、角度制或单位为 g 的加速度。
- 不读取 `GyroscopeUncalibrated.csv`、磁力计或 `Orientation.csv`，也不以线性加速度替代总加速度。

### 位置真值输入契约

| 必需列 | 含义 |
| --- | --- |
| `observation_utc_seconds` | Unix epoch 秒，与 IMU 时间基准一致 |
| `gt_valid` | 可解析为 `true` 的有效性标记，不使用 `1` 代替 |
| `gt_latitude`, `gt_longitude` | 纬度、经度，度 |
| `gt_height` | 高度，m，作为 WGS84 转 ENU 的高度输入 |

只使用标记有效且上述数值有限的行；按时间排序、去除重复时间戳，并取与预测的共同区间。地理位置转换为局部 ENU；其原点是共同区间内第一个有效真值位置。

**当前命令行入口是“推理后自动评估”的一体化脚本，运行成功需要位置真值文件。** 真值在局部轨迹保存后才读取，不进入神经网络或 EKF；当前没有 `--no-gt` 参数。没有真值时，局部推理可能已经保存，但随后的评估会失败。

模型文件的下载链接和默认目录见 [README](../README.md)。两条推理路径均不向数据集原始录制目录或权重目录写文件。

## 算法流程和坐标系

共同原则：仅使用六轴 IMU，先生成局部轨迹，再利用初始位置变化进行一次平面坐标对齐。所有位置单位为 m，速度为 m/s。局部 XY 初始方向任意，不能直接解释为东、北。

```mermaid
flowchart TD
    A[已标定陀螺仪与含重力加速度] --> B[公共时间区间 同步与100 Hz重采样]
    B --> C[RoNIN 持续运行Madgwick六轴姿态滤波]
    C --> D[200 Hz IMU与姿态插值 连续局部重力对齐]
    D --> E[预训练O2网络 输出水平速度]
    E --> F[梯形积分 二维局部轨迹]
    B --> G[TLIO Madgwick仅提供10 s时的初始姿态]
    G --> H[200 Hz机体系IMU 原始TLIO EKF]
    H --> I[窗口姿态重建 O2位移及协方差 更新EKF]
    I --> J[三维滤波状态 取水平轨迹评估]
    F --> K[共同评估 前累计10 m固定旋转和平移]
    J --> K
    L[位置真值 仅用于初始化对齐和评分] --> K
    K --> M[初始化结束后的误差指标与轨迹图]
```

### RoNIN 分支

1. 两路 IMU 线性重采样到 100 Hz，运行 Madgwick 六轴滤波，增益 **0.033**。首个加速度样本初始化倾斜，航向任意；不额外扣除陀螺仪零偏。
2. 前 **10 s** 用于姿态预热，之后才开始模型窗口。IMU 线性插值到 200 Hz，四元数用 SLERP 插值；旋转角速度和总加速度到连续的局部重力对齐坐标系，保留重力分量。
3. 冻结 `resnet18_eq_frame_o2` 权重，输入 **200 点、约 1 s** 的窗口，每 **10 点**滑动一次，输出局部 XY 速度，即 **20 Hz**。
4. 将速度时间戳放在窗口中点，用梯形积分生成二维位置。窗口计算和插值需要缓存，不是零延迟输出。

### TLIO 分支

1. 同样完成 100 Hz 同步；仅利用最初 10 s 的 Madgwick 输出初始化 EKF 姿态。位置、速度和残余 IMU 零偏初始化为零，保留原实现首次网络更新时的零位置/零速度重置。
2. **机体系** IMU 插值到 200 Hz 后进入原始 EKF。后续姿态、速度、位置和残余零偏由 EKF 估计，不持续注入 Madgwick 姿态。
3. 使用滤波器历史姿态和窗口内陀螺仪积分，为网络构造局部重力对齐的 200 点窗口。网络使用 `eq_o2_frame_fullCov_2vec_2deep`，每 50 ms 预测三维位移及协方差。
4. 保留学习坐标系的逆旋转、协方差转换和原始 EKF 更新。沿用上游命令行噪声设置、协方差倍率 **10**、Mahalanobis 门限检验和重力常数 **9.81 m/s²**。
5. 保存 **20 Hz** 滤波状态，默认采样范围与 RoNIN 相同。这里的位置来自滤波器，不是将网络位移当作瞬时速度积分。

四元数输出均为 **`w,x,y,z`**，表示设备坐标到局部参考坐标的旋转。传给 SciPy `Rotation.from_quat` 时需重排为 `x,y,z,w`。TLIO 的零偏估计仍以设备轴系表示。

### 共同的前累计 10 m 对齐

设共同时间戳下的局部预测和真值水平位置为 $p_i,g_i$。默认使用 `continuous` 协议：

1. 相邻真值间隔超过 **1.5 s**，或水平位移除以时间超过 **3 m/s**，标记为连续性断点。
2. 遇到断点，清空累计距离；最后一个断点后等待 **10 s**，选择新锚点 $a$。期间再出现断点则重新等待。无断点时仍从 $a=0$ 开始。
3. 在同一连续段内，首次累计到 **10 m** 即结束；区间仅由真值及时间戳决定，两条 baseline 共用。

$$
j=\min\left\{k:\sum_{i=a+1}^{k}\|g_i-g_{i-1}\|_2\ge10\ \mathrm{m}\right\}.
$$

在同一初始区间内，累加位移**向量**得到 $\Delta p=p_j-p_a$、$\Delta g=g_j-g_a$。固定方向偏置与对齐位置为：

$$
\delta=\operatorname{atan2}(\Delta g_y,\Delta g_x)
-\operatorname{atan2}(\Delta p_y,\Delta p_x),\qquad
\widetilde p_i=R(\delta)(p_i-p_a)+g_a.
$$

这里 $R$ 是二维旋转矩阵。**选区间用累计路径长度，求方向用累计位移向量的方向，平移也使用新锚点。** 不按预测误差选段，不拟合尺度，不更新后续方向，也不使用设备真值 yaw。若该区间的预测或真值净位移小于 **0.5 m**，明确报错，不为某个模型另选区间。

变换到 $j$ 时刻才可用；图中更早的点是回溯变换。主指标只计算 $i>j$ 的点。原始真值和初始化后的位置评分样本保持不变，60 s 相对位移配对不能跨越断点。筛查阈值针对当前约 1 Hz 步行数据，不保证发现缓慢漂移，也不修复参考系统坐标重置。详细证据与复现实验见[真值跳变检查及修复](REFERENCE_JUMP_FIX_ZH.md)。

## 读取结果

| 位置 | 用途 |
|---|---|
| `<work-root>/summary.csv` | 批次汇总。主指标为 `mean_initial_post_rmse_m` |
| `<work-root>/per_sequence.csv` | 按场次、行人、模型列出初始化窗口和误差 |
| `<out-root>/<场次>/<行人>/<实验名>/summary.csv` | 该条录制的初始对齐指标 |
| `<实验名>/reference-audit/` | 真值异常记录、连续性标记和起始段诊断图 |
| `<实验名>/<模型>/trajectory_local.csv` | 局部轨迹，适合自行初始化 |
| `<实验名>/<模型>/trajectory_initial_aligned.csv`、`initial_alignment.json` | 初始对齐的轨迹、刚体变换、锚点时刻和文件哈希 |
| `<实验名>/<模型>/evaluation/evaluation.csv` | 参考位置时刻的对齐误差，按 `post_initialization` 筛选主评分样本 |
| `<实验名>/<模型>/evaluation.csv`、`trajectory_aligned_offline.csv` | 全程拟合诊断，使用了整条参考轨迹 |

模型子目录为 `ronin/` 或 `tlio/`。RoNIN 报告里的 `Madgwick` 指姿态算法。跨仓库比较前，请核对 ENU 原点、初始化起止时刻和评分时间戳。轨迹用于融合时还应确认允许的参考辅助条件，避免将含真值的评分表当作观测输入。

### 轨迹 CSV

| 文件 | 字段 | 解释 |
| --- | --- | --- |
| `trajectory_local.csv` | `timestamp_ns` | 原始 epoch 纳秒，20 Hz |
| 同上 | `local_x_m,local_y_m` | 任意初始方向的局部水平位置 |
| 同上 | `local_vx_mps,local_vy_mps` | RoNIN 网络速度；TLIO 滤波速度 |
| 同上，仅 TLIO | `local_z_m,local_vz_mps` | 局部竖直位置和速度，不计入当前主指标 |
| `trajectory_initial_aligned.csv` | `east_m,north_m` | 固定对齐后的 ENU 平面位置，m |
| 同上 | `velocity_e_mps,velocity_n_mps` | 经同一固定旋转后的速度，m/s |
| 同上 | `initialization_complete` | 是否严格晚于 10 m 初始化结束时刻 |
| 对齐目录下 `evaluation.csv` | `timestamp_ns,elapsed_s` | 有效真值时刻；从首个共同真值样本起算的秒数 |
| 同上 | `gt_e_m,gt_n_m` | 真值 ENU 水平位置 |
| 同上 | `initial_aligned_e_m,initial_aligned_n_m` | 在相同真值时刻插值并对齐的预测位置 |
| 同上 | `horizontal_error_m,post_initialization` | 水平误差范数，以及是否计入主评估 |
| 同上 | `gt_dt_s,gt_step_m,gt_speed_mps` | 到达该样本的真值时间间隔、水平位移及平均速度 |
| 同上 | `gt_gap_flag,gt_speed_flag,gt_discontinuity` | 时间缺口、速度异常及二者合并标记 |
| 同上 | `gt_segment,gt_anchor_ready` | 连续段编号，以及是否已通过断点后的等待期 |

### NPZ 诊断数据

- RoNIN `orientation_6d.npz`：`timestamp_ns`、`quat_wxyz`，为全处理区间的 100 Hz Madgwick 姿态，包含预热阶段。
- TLIO `filter_diagnostics.npz`：`timestamp_ns`、`quat_wxyz`、`gyro_bias`（rad/s）、`accel_bias`（m/s²）、`state_covariance_diagonal`。
- TLIO 协方差对角线按旋转误差、速度、位置、陀螺仪零偏、加速度计零偏排列，每组 3 维；保存的是**方差**，不是标准差。

TLIO 同目录还会自动导出 `uncertainty_local.csv`，包含整数纳秒 `timestamp_ns` 和上述 15 个分量各自的方差、标准差，共 31 列；时间戳与 `trajectory_local.csv` 逐行一致。字段名包含轴、`variance` 或 `std` 和单位，例如 `local_position_x_variance_m2`、`local_position_x_std_m`。旋转误差、速度和位置使用滤波器局部坐标系，零偏使用 IMU 轴；旋转误差不是欧拉角。标准差由方差开平方得到，不代表实测误差，也未转换到对齐后的 ENU 坐标系。该文件不包含网络窗口位移协方差或状态间交叉协方差。

如需从已有滤波状态重新导出不确定性，可运行 [export_tlio_uncertainty.py](../scripts/export_tlio_uncertainty.py)。该命令会覆盖对应推理目录下的同名 CSV，建议在工作副本中操作。

### 指标如何读取

| `aggregate.csv` 字段 | 含义 |
| --- | --- |
| `sequences` | 实际参与评估的记录数 |
| `mean_initial_post_rmse_m` | 每条记录初始化后的水平位置 RMSE，再对记录等权平均 |
| `median_initial_post_rmse_m` | 上述逐记录位置 RMSE 的中位数 |
| `mean_initial_post_relative60_rmse_m` | 每条记录初始化后的 60 s 相对位移 RMSE，再等权平均 |
| `mean_initial_full_rmse_m` | 包含初始化段，非论文主指标 |
| `mean_offline_full_rmse_m` | 使用整段真值最佳旋转和平移，只有诊断用途 |

位置 RMSE 为 $\sqrt{\operatorname{mean}(\|\widetilde p_i-g_i\|_2^2)}$。60 s 指标比较两个端点间的预测与真值位移，不单独对齐每个片段；端点时间差容差为 0.1 s，不能跨越被标记的连续性断点（旧版超过 2 s 的缺口限制也保留），两个端点都在初始化结束后。

## 复用工作目录

每个模型在 `<work-root>/<模型>/` 下生成 `inference/` 和 `alignment-10m-continuous/`。前者存放局部推理及诊断文件，后者保存初始对齐后的 `aggregate.csv`、`per_sequence.csv` 和核验结果。修改初始化距离时，报告目录名也会相应变化。

以下命令复用上文正式批次的 `$work`，需要保留完整推理子目录。两条命令各自创建新的报告目录，重跑时请换一个未使用的输出路径。

```bash
python -B scripts/evaluate_initial_alignment.py \
  --result-root "$work/ronin/inference" --label Madgwick \
  --out-root "$work/ronin/recheck" --protocol continuous --initialization-distance-m 10

python -B scripts/evaluate_initial_alignment.py \
  --result-root "$work/tlio/inference" --label TLIO-EKF \
  --out-root "$work/tlio/recheck" --protocol continuous --initialization-distance-m 10
```

按需用 `--protocol legacy` 重现旧版跨缺口累计距离的评估。只有重评脚本支持切换协议。单条正式结果目录和精简的汇总表缺少批次级输入，不能直接作为 `--result-root`。

### 生成两种方法的对比报告

[对比脚本](../scripts/summarize_tlio_baseline.py) 要求两种模型均完成 **13 条完整录制**，并使用同一组输入、时间戳和初始化窗口。脚本会核对哈希、重新计算固定变换与指标，在 TLIO 工作目录内创建 `report-continuous/`。单条试跑直接查看该次 `summary.csv`。

```bash
python -B scripts/summarize_tlio_baseline.py \
  --ronin-root "$work/ronin" --tlio-root "$work/tlio"
```

### 分步运行脚本

统一入口已串联推理、检查和评估。调试时也可分别使用 [RoNIN](../scripts/ronin_pedroam_6d.py) 或 [TLIO](../scripts/tlio_pedroam.py) 推理脚本。两者的 `--out-root` 都指向尚不存在的推理目录，需位于数据集之外。RoNIN 的 `--checkpoint-root` 使用两个模型目录的父目录，TLIO 分步脚本则直接接收 `TLIO_o2/`。

## 常见问题

| 现象 | 检查方法 |
|---|---|
| 找不到录制或权重 | 检查数据根目录下是否有 `recordings/`，以及权重目录层级和配套配置 |
| `FileExistsError` | 更换实验名和工作目录，保留原有结果 |
| IMU 时间戳不递增或缺口超过 100 ms | 检查传感器时间单位和连续性，按连续区间整理输入 |
| 无法完成初始化或无评分时间 | 检查参考有效标记、时间重叠范围及断点，短样例可增加截取时长 |
| 两种模型结果难以比较 | 检查是否都使用相同的有效区间、初始化阈值和评分时刻 |
| 60 秒相对位移误差为空 | 检查初始化后是否有同一连续段内的有效配对。缺少配对不表示误差为零 |

测试命令和各阶段代码索引见 [scripts/README.md](../scripts/README.md)。
