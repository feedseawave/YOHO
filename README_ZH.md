# YOHO — You Only Hold Once

**100% 纯 ONNX 肌肉骨骼握持人因评估器（精确 BPP 23 自由度 × 39 肌肉 MyoHand 静力学求解 · 5 指接触 · 3D 俯仰角 · 3CC-r 动态疲劳 · 浏览器 WebGPU/WASM 实时推理）**

[![License: MIT Code](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Weights: Research Only](https://img.shields.io/badge/Weights-Research%20%2F%20Non--Commercial-orange.svg)](LICENSE)
[![Live Browser Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20Demo-Pure--ONNX%20WebGPU%20%2F%20WASM-blue.svg)](https://huggingface.co/spaces/feedseawave/YOHO)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-feedseawave%2FYOHO-yellow.svg)](https://huggingface.co/feedseawave/YOHO)
[![Pure ONNX](https://img.shields.io/badge/Runtime-100%25%20Pure%20ONNX-brightgreen.svg)](#系统架构100-纯-onnx)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/feedseawave/YOHO/blob/main/colab_train_and_demo.ipynb)

[English](README.md) | **简体中文**

![YOHO v2.0 多源无泄漏训练与验证曲线](assets/training_curves_v2_0.png)

---

## 项目简介

**YOHO (You Only Hold Once) v2.0** 是一款面向 **人因工程（Human Factors & Ergonomics）、工业设计与硬件 UX 团队** 的纯视觉（非大模型）握持生物力学与肌肉负荷评估系统。仅需**单张 RGB 照片或实时摄像头画面**，即可输出**单手（21 关节）或双手（42 关节）**亚像素 2D/3D 骨架、5 指物体接触概率、3D 持机俯仰角、牛顿刚体倾覆力矩（`N·m`）、6 大解剖肌群静力募集度（`%MVC`）及 3CC-r 动态疲劳曲线，并具备严格的开放世界非手与独立放置手机拒识能力。

> **免安装在线体验**：直接打开 [YOHO v2.0 浏览器在线 Demo](https://huggingface.co/spaces/feedseawave/YOHO) —— 完全基于 `onnxruntime-web`（**WebGPU 优先 + WASM SIMD 自动回退**）、支持 **Live Webcam 实时摄像头推理** 与右上角实时性能面板（`WebGPU/WASM · FPS · ms · 59.0 MB`），配合浏览器原生 Exact-BPP MyoHand 39 肌肉求解器，**100% 本地运行，照片与摄像头画面绝不上传服务器**。

### YOHO v2.0 四大核心升级

1. **类别解耦 Stage-1 开放世界检测器（`yoho_det.onnx`，4.58M 参数 / 17.51 MB，10 列输出）**：
   - 升级为 **类别解耦 `4×C` 回归头**（`[hand(5), device(5)]`）、逐类 Top-K 分配与非零零 IoU GIoU 梯度，彻底消除手部与手持设备同心重叠时的回归冲突；
   - 在 **111,750** 张多尺度样本（COCO-WholeBody + COCO 手持设备 + 3.2 万张真实非手负样本 + FreiHAND 3D 贴屏近景 + 1.6 万张 DexYCB-MV 真实遮挡握持）上训练，严格部署口径评测（NMS + `max_hands=2` + 1-to-1 `IoU≥0.50` + 正图 FP 惩罚）下达 **`dev_F1 = 0.844` (`AP50 = 0.809`)**、**`hand_F1 = 0.750` (`Prec = 88.4%`, `AP50 = 0.643`)**、开放世界负样本拒识 **`98.5%`**（桌面 CPU `15.9 ms`）。
2. **遮挡 3D 精修 + 5 指物体接触 + 3D 重力俯仰角（`yoho_biomech.onnx`，10.83M 参数 / 41.44 MB）**：
   - 在 `ConvNeXt-Pico + 64×64 FPN + 512-Bin SimCC` 基础上新增 **2D 对齐残差 3D 精修头**、**5 指物体接触概率头（`finger_contact [5]`）** 与 **3D 重力俯仰角头（`gravity_pitch [2]`）**，配合混合精度下 FP32 SimCC 解码与 `.detach()` 梯度隔离；
   - 在严格零泄漏多源数据上联合训练：**FreiHAND（8 相机对齐连续块划分）** + **COCO-WholeBody（`is_val=True` 纯人类 GT 验证）** + **DexYCB-MV（`CC BY-NC 4.0`，纯 MIT 流式抽取，零 GPLv3、零 MANO `.pkl`）**；
   - FreiHAND 8 相机未见测试集达 **3D `PA-MPJPE = 7.85 mm`**；DexYCB-MV S0 遮挡未见序列达 **3D `PA-MPJPE = 7.22 mm`**、**5 指接触 F1 = `92.5%`**、**3D 重力俯仰角 MAE = `0.98°`**；**真实端到端全图评测（零 GT 裁剪框）**手部检出 **`100.0%`**、负样本拒识 **`100.0%`**、均像素误差 **`4.57 px`**。
3. **精确有效集 BPP MyoHand 39 肌肉求解器 + 触点/倾角耦合力学 + 3CC-r 动态疲劳（`src/biomechanics.py` & `web_demo/myohand_solver.js`）**：
   - 用 **Exact Active-Set Block Principal Pivoting（BPP）** 替代旧版欠收敛 24 步 PGD（`KKT = 9.71e-17`，Python ↔ 浏览器 JS 含触点权重调制误差 **`0.000%`**），并引入 Gram-Schmidt 严格正交掌面坐标系与共线退化门控；
   - 直接以真实物理与生理量纲输出：**峰值 `%MVC`**、**6 大解剖肌群 `%MVC`（标出 `15% MVC` Rohmert 警戒线）**、**倾覆力矩（`N·m`）**、**力臂（`mm`）**、**防滑夹持力（`N`，由 v2.0 5 指接触概率守恒分配）**、**3D 持机倾角（`-75°..+90°`）**、**3CC-r 动态疲劳恢复曲线**，以及 60 FPS 实时 **绿/黄/红「克重不适阈值条（`60–650 g`）」**。
4. **公开前臂表面肌电零样本无泄漏验证（PhysioNet Hyser v2.0.0，10 例公开记录）**：
   - 使用 [scripts/bench_semg_validation.py](scripts/bench_semg_validation.py) 在公开 **PhysioNet Hyser v2.0.0**（`ODC-By v1.0`，`subject01`–`subject10` 共 `4,860` 帧；全部力与肌电 `100% MVC` 标定严格来自独立 `mvc_dataset`，按台架约束建 15 自由度屈伸平衡）上零样本评测：掌侧屈肌 **`ρ = 0.630`**（`7/10` 胜过朴素合力），背侧伸肌 **`ρ = 0.570`**（**`8/10` 胜过朴素合力**），总负荷 **`ρ = 0.658`**，屈伸平衡 **`ρ = 0.747`**，`10/10` 掌侧屈肌特异、`8/10` 严格双向特异。

---

## 系统架构（100% 纯 ONNX）

```mermaid
flowchart LR
    A["单张 RGB 照片 / 实时摄像头"] --> B["Stage 1: yoho_det.onnx (4.58M 类别解耦 BiFPN, 384x384, 10列)"]
    B --> C{"检出有效手部?"}
    C -->|"无手部（或仅桌面独立手机）"| R["干净拒识（零幻觉骨架）"]
    C -->|"1-2 个手部上下文裁剪框"| D["Stage 2: yoho_biomech.onnx (10.83M ConvNeXt-Pico + 512-Bin SimCC + v2.0头)"]
    D --> E{"二次核验 hand_presence >= 0.48?"}
    E -->|"否"| R
    E -->|"是"| F["亚像素 2D + 精修 3D + 5指触点 + 3D俯仰角 + 神经网络 %MVC"]
    B -->|"设备框 + 克重(g)与质心偏移"| G["Stage 3: 精确 BPP 23-DoF x 39-Muscle MyoHand QP & 3CC-r 疲劳"]
    F --> G
    G --> H["峰值 %MVC + 6 肌群 %MVC + N·m/mm/N + 触点标签 + 克重阈值条 + 骨架热力图"]
```

---

## 核心无泄漏评测指标（YOHO v2.0）

> **标签来源说明**：所有 0–10 舒适度标签与 `%MVC` 监督信号均由 3D 手部运动学、牛顿刚体力矩与 OpenSim/MyoHand 解剖参数通过确定性 Exact-BPP 静力学求解器计算生成（`src/biomechanics.py`），**并非真实受试者主观打分或表面肌电（sEMG）实测值**。完整评测 JSON 见 [assets/metrics_v2.json](assets/metrics_v2.json)。

| 评测套件（零泄漏口径） | 指标 | **YOHO v2.0（纯 ONNX + Exact-BPP）** | 口径说明 |
| :--- | :--- | :---: | :--- |
| **FP32 ONNX 体积** | `yoho_det` + `yoho_biomech` | **`17.51 MB` + `41.44 MB`（`59.0 MB`）** | 同步提供原生 PyTorch `.safetensors`（零路径泄露） |
| **Stage-1 检测器验证集（5,592 图）** | **手部 F1 / 精确率 / AP50** | **`0.750` / `88.4%` / `0.643`** | 严格部署 NMS + `max_hands=2` + 1-to-1 `IoU≥0.50` + 正图 FP 惩罚 |
| **Stage-1 检测器验证集（5,592 图）** | **设备 F1 / 精确率 / AP50** | **`0.844` / `87.2%` / `0.809`** | 类别解耦 10 列 `[hand(5), device(5)]` |
| **Stage-1 检测器验证集（5,592 图）** | **开放世界负样本拒识率** | **`98.5%`** | COCO 非手与桌面独立设备场景 |
| **FreiHAND 未见测试集（8 相机对齐）** | **3D `PA-MPJPE` / 2D SimCC MAE** | **`7.85 mm` / `0.0176`** | 严格 8 相机连续块划分（零跨视角泄漏） |
| **FreiHAND 未见测试集（8 相机对齐）** | **综合 MAE (`ρ`/`r`) / `%MVC` MAE** | **`0.593` (`0.896`/`0.896`) / `8.44%`** | CoM 平衡 MAE `0.582`；Presence **`99.97%`** |
| **COCO-WholeBody 纯人类 GT 验证集** | **2D SimCC MAE / Presence 准确率** | **`0.0395` / `99.19%`** | `is_val=True` 严禁教师伪标签覆盖人类标注 |
| **COCO-WholeBody 纯人类 GT 验证集** | **3D `PA-MPJPE` / `%MVC` MAE** | **`8.27 mm` / `12.75%`** | 3D/力学子集覆盖率 **`37.8%`**（如实披露） |
| **DexYCB-MV S0 未见序列（4,000 帧）** | **遮挡 3D `PA-MPJPE` / 2D MAE** | **`7.22 mm` / `0.0242`** | 标准 DexYCB S0 未见序列划分（Presence **`99.98%`**） |
| **DexYCB-MV S0 未见序列（4,000 帧）** | **5 指物体接触 F1 (`P` / `R`)** | **`92.5%`（`91.7%` / `93.3%`）** | 基于真实抓取物分割与 3D 近邻监督 |
| **DexYCB-MV S0 未见序列（4,000 帧）** | **3D 重力俯仰角 MAE** | **`0.98°`** | 在标定桌面机位仰角 `[29.4°–90.0°]` 上评测 |
| **端到端全图评测（500 正 + 100 负）** | **手部检出 / 负样本拒识 / 2D EPE** | **`100.0%` / `100.0%` / `0.1058`（`4.57 px`）** | Stage-1 ONNX → Stage-2 ONNX（零 GT 裁剪框） |

### 公开前臂肌电基准零样本无泄漏验证（PhysioNet Hyser v2.0.0，`N = 10` 例公开记录）

| 评测指标（公开 PhysioNet Hyser 数据集，`N = 10`，`4,860` 帧） | 中位数 | 均值 ± 标准差 | 区间 | 配对胜率 / 特异性对照 |
| :--- | :---: | :---: | :---: | :--- |
| **外在屈肌预测 vs. 掌侧 128 通道 `FD+FP`（Spearman $\rho$）** | **`0.630`** | `0.633 ± 0.121` | `[0.456, 0.822]` | **`7/10`** 胜过朴素合力（中位数 `0.602`；`0 ms`: `0.555`） |
| **外在屈肌预测 vs. 掌侧 128 通道 `FD+FP`（Pearson $r$）** | **`0.667`** | `0.636 ± 0.180` | `[0.314, 0.936]` | 独立 `mvc_dataset` 生理 `%MVC` 标定 |
| **外在伸肌预测 vs. 背侧 128 通道 `ED+EP`（Spearman $\rho$）** | **`0.570`** | `0.499 ± 0.213` | `[0.122, 0.695]` | **`8/10`** 胜过朴素合力（中位数 `0.563`；Pearson 中位数 `0.608`） |
| **全前臂总负荷 vs. 256 通道肌电（Spearman $\rho$）** | **`0.658`** | `0.605 ± 0.116` | `[0.388, 0.722]` | 无偏移 `0 ms` 中位数：`0.559` |
| **屈肌–伸肌方向平衡指数（Spearman $\rho$）** | **`0.747`** | `0.690 ± 0.155` | `[0.304, 0.820]` | 因果力阈值门控（`||F|| >= 5.0 N`，零未来分位数） |
| **跨隔室交叉相关性（`屈肌→ED+EP` / `伸肌→FD+FP`）** | **`0.246` / `0.117`** | `0.250` / `0.097` | — | **`10/10`** 掌侧屈肌特异；**`8/10`** 严格双向特异（`S05/S08` 几乎纯屈指） |

![公开 PhysioNet Hyser 前臂 HD-sEMG 零样本验证](assets/semg_validation_hyser.png)

---

## 快速上手（纯 CPU，无需 PyTorch）

```bash
git clone https://github.com/feedseawave/YOHO.git
cd YOHO
pip install -r requirements-cpu.txt
python -m src.app
```

首次运行自动从 [Hugging Face Hub (`feedseawave/YOHO`)](https://huggingface.co/feedseawave/YOHO)（或 [GitHub Releases (`v2.0.0`)](https://github.com/feedseawave/YOHO/releases/tag/v2.0.0)）下载并执行 **SHA-256 校验** `models/yoho_det.onnx`（17.51 MB）与 `models/yoho_biomech.onnx`（41.44 MB），随后打开 `http://127.0.0.1:7860`。

### 从零复现 YOHO v2.0 训练

```bash
pip install -r requirements.txt
python scripts/train_v2.py --data-root /content/data --output-dir /content/yoho_v2_out --stage all
```

---

## 已知物理边界与开源协议

- **准静态肌骨仿真边界**：`%MVC` 基于人群平均 OpenSim MoBL-ARMS / MyoHand 右手解剖参数（左手镜像）的准静态最小疲劳求解，并非个体表面肌电实测或主观心理量表。
- **DexYCB S0 与俯仰角边界**：DexYCB 评测为标准 **S0 未见序列划分**，重力俯仰角监督范围覆盖标定桌面机位 `[29.4°–90.0°]`；仰卧举屏（`-65°`）等极端非桌面视角仍可通过页面倾角滑块手动仿真。
- **开源协议**：代码采用 **MIT License**；MyoHand 解剖参数表（`myohub/myo_sim` / MoBL-ARMS）与 `timm` 骨干遵循 **Apache 2.0**；发布的预训练权重因基于 FreiHAND、COCO-WholeBody 与 DexYCB（`CC BY-NC 4.0`）训练，严格限 **科研 / 非商业用途**。
