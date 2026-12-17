# YOHO — You Only Hold Once

**轻量级单手 / 双手握持人因舒适度评估模型（0–10 分制 · 9.12M 参数 · 纯 CPU ~10.8 ms ONNX · 浏览器本地直跑）**

[![License: MIT Code](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Weights: Research Only](https://img.shields.io/badge/Weights-Research%20%2F%20Non--Commercial-orange.svg)](LICENSE)
[![Live Browser Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20Demo-Browser%20WASM-blue.svg)](https://huggingface.co/spaces/feedseawave/YOHO)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-feedseawave%2FYOHO-yellow.svg)](https://huggingface.co/feedseawave/YOHO)
[![Model Size](https://img.shields.io/badge/ONNX%20FP32-35.4%20MB%20(9.12M)-brightgreen.svg)](https://github.com/feedseawave/YOHO/releases/tag/v0.4.0)
[![CPU Latency](https://img.shields.io/badge/CPU%20Inference-~10.8%20ms%20(No%20PyTorch)-success.svg)](#纯-cpu-快速运行免装-pytorch)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/feedseawave/YOHO/blob/main/colab_train_and_demo.ipynb)

[English](README.md) | **简体中文**

![YOHO v0.4 展示图](assets/yoho_hero_showcase.jpg)

---

## 项目简介

**YOHO（You Only Hold Once）** 是面向**人因工程与工业设计研究**的轻量级纯视觉（非大语言模型）多任务神经网络：仅需**一张普通实拍照片**，即可在**普通 CPU 上免装 PyTorch 毫秒级（~10.8 ms/手）**评估单手（21 关节）或双手（42 关节）握持手机、手柄、鼠标或手持设备时的舒适度，并自带**原生无手拒判机制**。

> **免安装在线体验**：直接打开 [YOHO 浏览器在线 Demo](https://huggingface.co/spaces/feedseawave/YOHO)（基于 `onnxruntime-web` WebAssembly）。**所有图片 100% 在你的浏览器本地推理，绝不上传任何服务器。**

### YOHO v0.4 核心升级（务实、透明的 3 阶段混合架构）
我们诚实承认数据与模型边界：单靠一个在 3.2 万张 FreiHAND 裸手 + 合成矩形上训练的 9M 小模型，无法同时在开放世界杂物拒判和野生像素级 2D 指节定位上打过百万级预训练检测器。因此 v0.4 采用**各司其职的 3 阶段混合流水线**，并将全部 3 个轻量权重统一托管在 Hugging Face 同仓库下（自动下载并写入本地缓存），真正做到**零配置开箱即用**：

* **阶段 1 — 手部 2D 骨骼定位（`MediaPipe HandLandmarker`，7.5 MB，Apache 2.0）**：自动执行 `原图 → 30% 边缘补边` 两步检测（救回贴边特写），输出精准贴合指节的 **21 / 42 关节 2D 骨架**（Python 端融合模式同时提供带畸变门控的 3D 关节角度）；
* **阶段 2 — 手机检测与物理 CoM 力臂（`EfficientDet-Lite0`，4.6 MB，Apache 2.0）**：定位 `cell phone` / `remote` 真实边框，直接基于几何位置计算**物理重心（CoM）偏移力臂**（画面显示青色 `CoM ⊕` 准星与力臂连线），并实现**铁壁无手拒判**（没手也没手机 → 直接拒绝，食物/桌面/书本等 0% 概率被画骨打分）；
* **阶段 3 — YOHO v0.4 神经网络人因评估器（`yoho_v0_4.onnx`，9.12M，35.37 MB，纯 CPU ~10.8 ms/手）**：相比 v0.3 升级为 **Spatial FPN（`14×14` + `7×7`）+ DSNT + 关节注意力池化**，引入 **3D 透视亮/暗屏 UI 手机合成**、**直搭边框大拇指门控修复**、**基于掩码提取的清晰真实无手背景负样本** 与 **双手双侧重心抵消**。遇到戴手套或极重遮挡导致手部关键点漏检的图时，仅在检测到真实手机且 `hand_presence ≥ 0.78` 时输出**重遮挡视觉舒适度估计（并主动隐藏 2D 骨架、绝不硬画歪骨）**；桌面单独放置的手机则干净拒判；
* **零后端纯浏览器静态 Demo（`web_demo/`）**：纯 HTML/CSS/JS + `onnxruntime-web` + MediaPipe WASM + Cache API 缓存，打开链接即用、无需任何开关或命令行。

### 0–10 分 5 维可解释生物力学拆解
1. **大拇指负荷（`thumb`）**：评估 TMC/MCP 外展、屈伸、反折与门控跨掌极限伸展；
2. **四指关节姿势（`finger_posture`）**：评估四指偏离功能中立位及关节背伸风险；
3. **指间展张与协同（`splay_synergy`）**：评估指间撑开张力与无名指/小指分离（捕捉“小指托底”代偿）；
4. **掌弓构型（`grip_arch`）**：评估手掌包络支撑与对掌抓握构型；
5. **重心平衡与防倾覆力矩（`com_balance`）**：评估竖屏头重脚轻、横屏单手侧抓悬臂力矩，以及双手对向托举的力矩抵消。

---

## 模型架构

```mermaid
flowchart LR
    A["单张 RGB 握持照片"] --> B["阶段 1: MediaPipe 手部检测 (原图 -> 30%补边)"]
    A --> C["阶段 2: EfficientDet-Lite0 设备检测"]
    B --> D{"0 / 1 / 2 手?"}
    C --> D
    D -->|"0 手且 0 设备"| R["硬拒判（绝不画骨）"]
    D -->|"0 手且有设备"| O["阶段 3: YOHO 重遮挡估计（隐藏骨架）"]
    D -->|"1-2 手"| E["阶段 3: YOHO v0.4 ONNX (9.12M)"]
    E --> F["0-10 舒适度 + 21 关节受压负荷"]
    C -->|"物理力臂 (65%)"| G["真实 CoM 力矩 / 双手重心合并"]
    F --> G
    B -->|"精准 2D 21/42 关节骨架"| H["最终叠加图 + 青色 CoM 准星"]
    G --> H
```

---

## 基准测试（YOHO v0.4）

基于 **FreiHAND** 连续 250-pose 防泄漏分块划分训练（20 epoch 基础训练 @ 78,180 样本/ep + 5 epoch 清晰真实无手背景热启动微调 @ 52,120 样本/ep）。在**更严苛的 v0.4 野生构图基准**（`±25°` 倾斜、`0.56–0.80×` 缩放、随机偏移、55% 3D 透视亮/暗屏手机遮挡、10–12% 负样本）上测试：

| 指标 | 验证集（最佳，Epoch 25） | 未见测试集（Unseen Test） |
| :--- | :---: | :---: |
| **参数量** | **9.12M** | **9.12M** |
| **单文件 FP32 ONNX 体积** | **35.37 MB** | **35.37 MB** |
| **纯 CPU 推理耗时（`onnxruntime`，免 PyTorch）** | **~10.8 ms / 手** | **~10.8 ms / 手** |
| **0–10 综合评分 MAE** | **0.674** | **0.676** |
| **0–10 综合评分 RMSE** | **0.879** | **0.884** |
| **重心倾覆力矩 MAE（`com_balance`）** | **0.594** | **0.590** |
| **2D 关键点 MAE（归一化图幅）** | **0.0274** | **0.0268** |
| **排序相关性（Spearman ρ）** | **0.840** | **0.833** |
| **线性相关性（Pearson r）** | **0.844** | **0.841** |
| **无手拒判准确率（Presence Acc）** | **1.000** | **1.000** |

*注：v0.3（验证 MAE `0.579`）仅在居中构图、纯黑屏、无负样本的简单验证集上评测。在真实野生实拍（亮屏 UI、偏心、远景、双手握持与无手图片）上，v0.4 的定位精度、评分稳定性与防幻觉拒判能力均有代际提升。*

![YOHO v0.4 训练与验证曲线](assets/training_curves_v0_4.png)

---

## 纯 CPU 快速运行（免装 PyTorch）

```bash
git clone https://github.com/feedseawave/YOHO.git
cd YOHO
pip install -r requirements-cpu.txt
python -m src.app
```

首次运行 `python -m src.app` 会自动从 [GitHub Releases (`v0.4.0`)](https://github.com/feedseawave/YOHO/releases/tag/v0.4.0)（并自动兜底 [Hugging Face Hub](https://huggingface.co/feedseawave/YOHO)）下载 `models/yoho_v0_4.onnx`（35.37 MB），随后打开 `http://127.0.0.1:7860`。兼容 v0.4 与 v0.3 的 `.onnx` / `.pt` 权重：

```bash
python -m src.app --checkpoint path/to/yoho_v0_4.onnx
```

### 本地启动纯浏览器静态 Demo

```bash
cd web_demo
python -m http.server 8000
# 浏览器打开 http://localhost:8000（自动从 HF Hub 拉取 yoho_v0_4.onnx 并写入本地缓存）
```

---

## 实验室小样本主观 0–10 分校准（可选）

```bash
python -m src.calibrate \
    --checkpoint models/yoho_v0_4.onnx \
    --csv lab_ratings.csv \
    --output lab_calibrator.json

python -m src.app \
    --checkpoint models/yoho_v0_4.onnx \
    --calibrator lab_calibrator.json
```

---

## 一键复现训练

点击顶部 **Open in Colab** 徽章打开自包含笔记本 `colab_train_and_demo.ipynb`，或在任意 GPU 环境执行：

```bash
git clone https://github.com/feedseawave/YOHO.git
cd YOHO
bash scripts/train_colab_v4.sh
```

---

## 许可与致谢

- **源代码**：采用 [MIT License](LICENSE) 开源。
- **YOHO 预训练权重**（`yoho_v0_4.onnx`、`yoho_v0_3.onnx`）：基于 **FreiHAND**（Zimmermann et al., *ICCV 2019*）训练，仅限**科研与非商业用途**。
- **第三方运行时模型与依赖**：Google MediaPipe `HandLandmarker`（`hand_landmarker.task`）与 `EfficientDet-Lite0`（`efficientdet_lite0.tflite`）均为**未修改原版**，遵循 **Apache 2.0 协议**分发；主干 `convnext_pico.d1_in1k` 来自 `timm`（Apache 2.0），浏览器端推理依赖 `onnxruntime-web`（MIT）。完整归属与 BibTeX 引用见 [LICENSE](LICENSE) 与 [README.md](README.md#license--citation)。
- **展示示例图**：`assets/` 与 `web_demo/examples/` 内的所有示例图均来自 **CC0 / 公共领域** 公开摄影素材。
