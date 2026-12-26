# YOHO — You Only Hold Once

**100% 纯 ONNX 肌肉骨骼握持人因评估器（彻底移除 MediaPipe · 23 自由度 × 39 肌肉 MyoHand 静力学求解 · 512-Bin SimCC · 支持本地 CPU 与浏览器 WebGPU/WASM 实时摄像头推理）**

[![License: MIT Code](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Weights: Research Only](https://img.shields.io/badge/Weights-Research%20%2F%20Non--Commercial-orange.svg)](LICENSE)
[![Live Browser Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20Demo-Pure--ONNX%20WebGPU%20%2F%20WASM-blue.svg)](https://huggingface.co/spaces/feedseawave/YOHO)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-feedseawave%2FYOHO-yellow.svg)](https://huggingface.co/feedseawave/YOHO)
[![Zero MediaPipe](https://img.shields.io/badge/Runtime-100%25%20Pure%20ONNX%20(Zero%20MediaPipe)-brightgreen.svg)](#系统架构100-纯-onnx零-mediapipe)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/feedseawave/YOHO/blob/main/colab_train_and_demo.ipynb)

[English](README.md) | **简体中文**

![YOHO v1.0 Public CC0 Showcase](assets/showcase_grid_v1_0.jpg)

---

## 项目简介

**YOHO (You Only Hold Once) v1.0** 是一款面向 **人因工程（Human Factors & Ergonomics）、工业设计与硬件 UX 团队** 的纯视觉（非大模型）握持舒适度与肌肉骨骼负荷评估系统。仅需**单张 RGB 照片**，即可输出**单手（21 关节）或双手（42 关节）**的亚像素骨架、牛顿刚体倾覆力矩（`N·m`）、6 大手部解剖肌群的静力募集度（`%MVC`）及 0–10 人因舒适度评分，并具备严格的开放世界非手与独立放置手机拒识能力。

> **免安装在线体验**：直接打开 [YOHO v1.0 浏览器在线 Demo](https://huggingface.co/spaces/feedseawave/YOHO) —— 完全基于 `onnxruntime-web`（**WebGPU 优先 + WASM SIMD 自动回退**）、支持 **Live Webcam 实时摄像头推理** 与右上角实时性能面板（`WebGPU/WASM · FPS · ms · 58.7 MB`），配合浏览器原生 MyoHand 39 肌肉求解器，**100% 本地运行，照片与摄像头画面绝不上传服务器**。

### YOHO v1.0 两大核心突破

1. **彻底干掉 MediaPipe 与 TFLite（100% 纯自研 ONNX 推理链路）**：
   - **Stage 1 检测器（`yoho_det.onnx`，4.58M 参数 / 17.50 MB）**：自研 `MobileNetV3-Large + BiFPN/PANet` 无锚框 QFL+GIoU 检测器（`384×384`，桌面 CPU 约 `10 ms`），在 **97,750** 张多尺度样本（COCO-WholeBody + COCO 手持设备 + 3.2 万张真实非手负样本 + FreiHAND 3D 贴屏近景）上训练，开放世界负样本拒识率达 **`98.5%`**，干净拒绝牛角面包、咖啡杯、笔记本、书本及桌面孤立手机。
   - **Stage 2 亚像素骨架与肌骨评估网络（`yoho_biomech.onnx`，10.76M 参数 / 41.17 MB）**：`ConvNeXt-Pico + 4 级 64×64 FPN + 512-Bin SimCC` 坐标分类与多任务肌骨网络（`256×256`），基于 **136,740** 样本/轮（FreiHAND 3D MyoHand + 48,000 张真实野外 COCO-WholeBody 手部裁剪 + 10,560 张野外真实负样本）离线蒸馏训练。彻底替代 v0.4 粗糙的 `14×14` DSNT 头，实现亚像素 21/42 关节骨架（FreiHAND 测试集 **`0.0164`** 2D MAE）、3D 姿态、6 肌群 `%MVC` 及二次 `hand_presence` 拒识把关（FreiHAND **`100%`**，COCO 野外 **`99.5%`**）。
2. **真正的 23 自由度 × 39 肌肉 MyoHand 生物力学引擎（`src/biomechanics.py` & `web_demo/myohand_solver.js`）**：
   - 摒弃 v0.4 启发式角度罚分，直接从 **MyoSuite / `myo_sim`（`myohand_r`，Apache 2.0，源自 OpenSim MoBL-ARMS）** 提取 23 自由度 × 39 块手腕/手部肌肉的真实峰值等长力 $F_{\max}$（`N`）、肌腱长度范围与有限差分力臂矩阵 $R(q) = -\partial l/\partial q$。
   - 实时求解 **Crowninshield & Brand (1981)** 有界二次最小疲劳肌肉募集优化（Python NumPy 约 `1.5 ms`，浏览器 JS `< 0.3 ms`），结合 Hill 力-长度增益、关节囊被动恢复力矩与 FDP/EDC 肌腱协同，输出真实物理量纲：**倾覆力矩 $\tau = m g d_\perp$（`N·m`）、力臂（`mm`）、防滑夹持力（`N`）与 6 大肌群 `%MVC`**。
   - **力学原生输出 + 可调节「克重不适阈值条（`60–650 g`）」**：不再强行把复杂生物力学压缩成未经主观标定的 `0–10` 舒适度总分，而是直接以物理与生理量纲为主视角输出 **峰值肌群募集度（`%MVC`）**、**6 大肌群 `%MVC`（标出 `15% MVC` Rohmert 静力耐力警戒线）**、**倾覆力矩（`N·m`）**、**防滑夹持力（`N`）** 与 **Rohmert 持续握持时长估算**；当多项力学指标同时超限时弹出客观「可能引起不适」警示，并在克重滑块上实时绘制 **绿（安全持续）→ 黄（中度负荷）→ 红（易发不适）** 三段阈值条，拖动克重或硬件质心偏移即可 60 FPS 直观看出手机重到多少克会引起不适。

---

## 系统架构（100% 纯 ONNX · 零 MediaPipe）

```mermaid
flowchart LR
    A["单张 RGB 照片"] --> B["Stage 1: yoho_det.onnx (4.58M MobileNetV3 + BiFPN, 384x384)"]
    B --> C{"检出有效手部?"}
    C -->|"无手部（或仅桌面独立手机）"| R["干净拒识（零幻觉骨架）"]
    C -->|"1-2 个手部上下文裁剪框"| D["Stage 2: yoho_biomech.onnx (10.76M ConvNeXt-Pico + 64x64 FPN + 512-Bin SimCC)"]
    D --> E{"二次核验 hand_presence >= 0.48?"}
    E -->|"否"| R
    E -->|"是"| F["亚像素 21/42 关节 2D/3D 骨架 + 神经网络 %MVC 与评分"]
    B -->|"设备框 + 用户设置克重(g)与质心偏移"| G["Stage 3: 牛顿力矩 & 23-DoF x 39-Muscle MyoHand QP 求解器"]
    F --> G
    G --> H["峰值 %MVC + 6 肌群 %MVC + N·m/mm/N + 克重不适阈值条 + 骨架热力图"]
```

---

## 核心评测指标（YOHO v1.0）

> **标签来源说明**：所有 0–10 舒适度标签与 `%MVC` 监督信号均由 3D 手部运动学、牛顿刚体力矩与 OpenSim/MyoHand 解剖参数通过确定性静力学求解器计算生成（`src/biomechanics.py`），**并非真实受试者主观打分或表面肌电（sEMG）实测值**。如需对齐实验室主观舒适度感受，请使用 `src/calibrate.py` 配合 30–100 条人工评分做 RidgeCV 小样本校准。

| 评测集 | 指标 | YOHO v0.4（旧混合版） | **YOHO v1.0（纯 ONNX + MyoHand）** |
| :--- | :--- | :---: | :---: |
| **运行时外部依赖** | MediaPipe / TFLite / PyTorch | 依赖 MediaPipe + EfficientDet | **零外部模型（100% 纯 ONNX）** |
| **模型体积** | 导出 FP32 ONNX | 35.4 MB + 12.1 MB MP | **17.5 MB (`det`) + 41.2 MB (`biomech`)** |
| **桌面 CPU 延迟** | 端到端单手（`onnxruntime`） | ~45 ms（含 MediaPipe） | **~90–125 ms（100% 纯 ONNX）** |
| **FreiHAND 未见测试集** | **0–10 综合舒适度 MAE** | 0.676 | **`0.561`** |
| **FreiHAND 未见测试集** | **质心力矩平衡 MAE** | 0.590 | **`0.393`** |
| **FreiHAND 未见测试集** | **6 肌群 MyoHand `%MVC` MAE** | N/A | **`5.83%`** |
| **FreiHAND 未见测试集** | **2D 关键点 MAE（归一化）** | 0.0268（`14×14` DSNT） | **`0.0164`（`512`-bin SimCC）** |
| **FreiHAND 未见测试集** | **Spearman ρ / Pearson r** | 0.833 / 0.841 | **`0.876` / `0.873`** |
| **FreiHAND 未见测试集** | **手部存在判别准确率** | 1.000 | **`1.000`** |
| **COCO-WholeBody 野外验证集** | **手部存在判别准确率（4,200 裁剪）** | N/A | **`0.995`** |
| **COCO-WholeBody 野外验证集** | **512-Bin SimCC 2D MAE / `%MVC` MAE** | N/A | **`0.0389` / `9.57%`** |
| **Stage-1 检测器验证集** | **开放世界非手负样本拒识率** | 依赖 MediaPipe | **`0.985`（自研）** |
| **Stage-1 检测器验证集** | **设备召回率 / 手部召回率** | 依赖 EfficientDet | **`0.763` / `0.728`（自研）** |
| **野外 CC0 实测抽检（28 张）** | **真实持机检出率** | — | **`27 / 28`（`96.4%`）** |
| **纯非手负样本抽检（8 张）** | **干净拒识（牛角面包/桌面手机/杯子/笔记本）** | — | **`8 / 8`（`100%`）** |

![YOHO v1.0 Training Curves](assets/training_curves_v1_0.png)

---

## 快速上手（纯 CPU，无需 PyTorch 与 MediaPipe）

```bash
git clone https://github.com/feedseawave/YOHO.git
cd YOHO
pip install -r requirements-cpu.txt
python -m src.app
```

首次运行将自动从 [GitHub Releases (`v1.0.0`)](https://github.com/feedseawave/YOHO/releases/tag/v1.0.0)（或自动回退至 [Hugging Face Hub](https://huggingface.co/feedseawave/YOHO)，HF 同时托管原生 PyTorch `yoho_det.safetensors` 与 `yoho_biomech.safetensors` 便于科研直接加载与微调）下载 `models/yoho_det.onnx`（17.5 MB）与 `models/yoho_biomech.onnx`（41.2 MB），并在浏览器打开 `http://127.0.0.1:7860`。

### 本地运行纯浏览器 WebGPU / WASM 演示

```bash
cd web_demo
python -m http.server 8000
# 浏览器打开 http://localhost:8000
```

---

## 已知物理边界与开源协议

- **准静态肌骨仿真边界**：`%MVC` 基于人群平均 OpenSim MoBL-ARMS / MyoHand 右手解剖参数（左手镜像）的准静态最小疲劳求解，并非个体表面肌电实测或主观心理量表。
- **单目视觉遮挡与接触力不可观**：单张正面 2D 照片难以区分机身后方悬空 2–5 mm 的手指与轻触手指；极暗纯黑逆光剪影或高度重叠交错的双手可能触发拒识或合并为单手。
- **开源协议**：代码采用 **MIT License**；MyoHand 解剖参数表（`myohub/myo_sim` / MoBL-ARMS）与 `timm` 骨干网络遵循 **Apache 2.0**；发布的预训练权重因基于 FreiHAND 与 COCO-WholeBody 训练，严格限 **科研 / 非商业用途**。
