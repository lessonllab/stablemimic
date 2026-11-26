# StableMimic（Unitree G1 / mjlab 完整复现）

本项目基于论文 ***StableMimic: Smooth Human-Like Recovery for Humanoid Motion Tracking***（[arXiv:2608.02385](https://arxiv.org/abs/2608.02385)），在 `mjlab` + Unitree G1（29 DoF）上完成了端到端的纯从零训练复现。

单策略采用**本体感觉门控双专家架构（Proprioception-Gated Dual-Expert MoE）**，在不依赖外部起身触发器、运行时起身参考或模式切换的前提下，统一完成 LAFAN1 全舞跟踪、意外倒地后拟人起身，以及无缝切回继续跟踪推进中的舞蹈指令。

---

## 核心架构与关键复现机制

- **网络与信息边界（严格对齐论文 Table II & V）**
  - **Actor（MoE）**：双专家各 `512-256-128`（ELU，29 维均值输出），输入 4 帧历史 `4 × 221 = 884` 维（实时指令 + 本体感觉，58 维起身参考槽永久置零）；本体感觉门控 `128-64-2`，仅输入 4 帧本体感觉 `4 × 93 = 372` 维；共享标量标准差，总参数量精确等于论文的 **`1,298,301`**。同时支持论文消融对比的 `Single-MLP`（`1024-512-256`）架构（`--architecture single-mlp`）。
  - **Privileged Critic**：输入 `4 × 357 = 1,428` 维（含训练期隐藏起身参考与无噪本体状态），`512-256-128 -> 1`，总参数量精确等于论文的 **`896,001`**。
- **核心训练修复与激励相容设计**
  1. **航向不变起身核**：全身刚体姿态核对齐到当前 `root_yaw` 帧，起身阶段根姿态核仅约束俯仰/侧倾，消除 Actor 不可观测的全局航向漂移。
  2. **跟踪偏离硬终止**：跟踪阶段启用 BeyondMimic 躯干高度（`> 0.25 m`）、重力投影（`> 0.8`）与四肢末端高度（`> 0.25 m`）终止，过渡期豁免，杜绝站桩混分。
  3. **双侧相位分箱失败自适应采样**：按 1 s（50 帧）分箱维护 EMA 失败率，以 50% 困难分箱 + 50% 均匀采样覆盖 Tracking 与 Recovery。
  4. **消除起身末端套利与切出价值悬崖**：起身过程中（`rec_frame < rec_end`）维持 `2.5×` 奖励系数；到达参考末端后未站直降至 `0.25×`、已站直降至 `1.0×`，并给予净值 `+2.0` 的站稳切换奖励与 `0.5 -> 1.0` 的平滑过渡权重，彻底消除双膝跪地刷分与门控站立卡死。
  5. **地面穿地修正与分阶段扰动隔离**：开启 `--grounded-resets` 消除随机倒地复位穿地；随机速度扰动 `push_robot` 仅作用于 `TRACKING` 阶段。

---

## 30,000 轮纯从零复现成绩

> 100% 随机初始化从零训练（4,096 环境、50 Hz、30,000 轮，RTX 5080 耗时约 5.3 小时），无任何公开权重初始化或教师蒸馏。

### 1. 完整 LAFAN1 八舞无外力跟踪（表 III，75,934 有效帧）

| 指标 | 本次 30k 从零复现 | 论文表 III |
| :--- | ---: | ---: |
| **MPBPE (mm)** ↓ | **41.20** | 28.53 |
| **MJAE (10⁻³ rad)** ↓ | **122.21** | 88.83 |
| **MJAVE (10⁻³ rad/s)** ↓ | **809.05** | 798.22 |
| **Rel. acc. (mm/frame²)** ↓ | **2.36** | 2.08 |
| 平均航向误差 | **3.53°** | — |
| 完整无跌倒支数 | **6 / 8**（另 2 支跌倒后 2/2 自主站起） | 8 / 8 |

单支最佳表现：`dance2_subject3`（`35.41 mm`）、`dance1_subject3`（`35.98 mm`）、`dance2_subject5`（`37.80 mm`）。

### 2. 起身与推倒恢复（表 IV 协议）

| 评测协议 | 成功站稳 | 严格接回舞蹈 | 接回后复摔 | 摔后 3 s 正功 $E^+$ |
| :--- | ---: | ---: | ---: | ---: |
| **92 静止倒地起身** | **77 / 92 (83.7%)** | **76 / 92 (82.6%)** | **0** | **0.24 kJ** |
| **100 次片头推倒（525–575 N）** | **51 / 100** | **45 / 100** | **0** | **0.45 kJ** |
| **100 次舞蹈中段推倒（525–575 N）** | **62 / 100** | **39 / 100** | 1 | **0.60 kJ** |

---

## 目录结构

```text
stablemimic/
├── README.md
├── motion_data_npz/
│   └── stablemimic_v1/          # LAFAN1 完整 8 舞 + 92 段起身参考（50 Hz）
├── results/
│   ├── model_30000.pt           # 30,000 轮纯从零训练最终权重
│   ├── policy_v4_30000.onnx     # 已校验部署 ONNX（884 + 372 -> 29 + 2）
│   ├── config.json              # 训练配置与源码校验和
│   ├── metrics.jsonl            # 全程 30,000 轮训练曲线
│   ├── eval30k_tracking.json    # 完整八舞跟踪评测
│   ├── eval30k_static_92.json   # 92 静止倒地起身评测
│   ├── eval30k_push_100.json    # 100 次片头推倒评测
│   ├── eval30k_push_mid_100.json# 100 次舞蹈中段推倒评测
│   ├── eval30k_push_mid_100_t0.mp4 # 舞蹈中段推倒→起身→接舞示例视频
│   └── eval30k_push_mid_100_t0.png # 关键帧分镜图
├── scripts/
│   ├── run_stablemimic.py       # 统一 CLI 入口（prepare / train / benchmark / export）
│   ├── render_stablemimic_rollout.py # MP4 视频与分镜图渲染
│   └── ...
└── stablemimic/                 # 核心算法、任务环境与策略模块
    ├── task.py                  # 奖励核、终止条件、PhaseBinSampler、门控监督
    ├── policy.py                # GatedActor (MoE)、SingleMLPActor、StablePPO、DeploymentActor
    ├── cli.py                   # 训练、评测与 ONNX 导出流程
    ├── benchmark.py             # 表 III / 表 IV 确定性评测协议
    ├── motions.py               # 动作准备与地面穿地几何修正
    └── ...
```

---

## 运行环境与快速开始

在 `/home/ljc/stablemimic` 根目录执行（使用隔离环境 `-I` 加载 `mjlab` 与 `rsl_rl`）：

```bash
PY=/home/ljc/superamp/supermimic/.venv/bin/python
run_sm() { "$PY" -I scripts/run_stablemimic.py "$@"; }
```

### 1. 从零复现训练（30,000 轮）

```bash
# MoE 双专家（默认）
run_sm train \
  --variant paper --architecture moe --motion all --mode joint \
  --grounded-resets --num-envs 4096 --iterations 30000 \
  --std 1.0 --entropy-coef 0.0035 --learning-rate 0.001 \
  --bf16 --compile-rewards --log-every 50 --save-every 250 --snapshot-every 2500 \
  --run logs/new_moe_30k

# Single-MLP 消融对比
run_sm train \
  --variant paper --architecture single-mlp --motion all --mode joint \
  --grounded-resets --num-envs 4096 --iterations 30000 \
  --std 1.0 --entropy-coef 0.0035 --learning-rate 0.001 \
  --bf16 --compile-rewards --save-every 250 --snapshot-every 2500 \
  --run logs/new_single_mlp_30k
```

### 2. 全量评测（表 III / 表 IV / 静止倒地）

```bash
CKPT=results/model_30000.pt

# 完整八舞跟踪
run_sm benchmark --checkpoint "$CKPT" --case tracking --motion all \
  --output logs/eval_tracking.json

# 100 次四方向分层推倒恢复（片头）
run_sm benchmark --checkpoint "$CKPT" --case push --motion all \
  --num-envs 100 --seed 20261118 --output logs/eval_push.json \
  --record-rollout logs/push_t0.npz --record-trial 0

# 100 次舞蹈中段推倒恢复
run_sm benchmark --checkpoint "$CKPT" --case push --motion all \
  --num-envs 100 --seed 17621 --sample-dance-phase --output logs/eval_push_mid.json

# 92 静止倒地起身
run_sm benchmark --checkpoint "$CKPT" --case static --motion all \
  --num-envs 92 --output logs/eval_static.json
```

### 3. 渲染视频与导出部署 ONNX

```bash
FFMPEG=$("$PY" -I -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")

# 渲染 MP4 回放视频与关键帧分镜图
"$PY" -I scripts/render_stablemimic_rollout.py logs/push_t0.npz logs/push_t0.mp4 --ffmpeg "$FFMPEG"
"$PY" -I scripts/render_stablemimic_rollout.py logs/push_t0.npz logs/push_t0.png --keyframes 0.5 1.5 3.0 5.0 8.0 12.0

# 导出并自动校验 ONNX（动作与门控权重逐项对齐）
run_sm export --checkpoint results/model_30000.pt --output logs/policy_30000.onnx
```
