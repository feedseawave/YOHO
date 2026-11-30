# YOHO — You Only Hold Once

**轻量级单图手持握持人因舒适度评估模型（0–10 分制 · 8.71M 参数 · 纯 CPU ~10.7 ms ONNX）**

[![License: MIT Code](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Weights: Research Only](https://img.shields.io/badge/Weights-Research%20%2F%20Non--Commercial-orange.svg)](LICENSE)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-feedseawave%2FYOHO-yellow.svg)](https://huggingface.co/feedseawave/YOHO)
[![Model Size](https://img.shields.io/badge/ONNX%20FP32-33.8%20MB%20(8.71M)-brightgreen.svg)](https://github.com/feedseawave/YOHO/releases/tag/v0.3.0)
[![CPU Latency](https://img.shields.io/badge/CPU%20Inference-~10.7%20ms%20(No%20PyTorch)-success.svg)](#纯-cpu-快速运行免装-pytorch)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/feedseawave/YOHO/blob/main/colab_train_and_demo.ipynb)

[English](README.md) | **简体中文**

---

## 项目简介

**YOHO（You Only Hold Once）** 是面向**人因工程与工业设计研究**的轻量级纯视觉（非大语言模型）多任务神经网络：仅需**一张普通实拍照片**，即可在**普通 CPU 设备上免装 PyTorch 毫秒级（~10.7 ms/图，约 94 FPS）**评估用户握持手机、手柄、鼠标或手持设备时的舒适度。

### 核心特点
* **8.71M 超轻量参数 / 33.77 MB 单文件 ONNX**：基于 `convnext_pico.d1_in1k` + 共享瓶颈多任务头，无需 GPU 即可在普通 CPU 设备上离线流畅运行；
* **抗黑色手机屏重度遮挡**：训练时引入物理级 **竖屏 + 横屏虚拟手机机身遮挡合成**、**±55° 手部旋转** 与 **左右手原生镜像对称**，在连 MediaPipe 都会漏检或骨骼深度塌陷的正面黑屏场景下，依然能“透视”屏幕追踪 21 个手部关节；
* **0–10 分制 + 5 维可解释生物力学拆解**：
  1. **大拇指负荷（`thumb`）**：评估 TMC/MCP 外展、屈伸、反折与跨掌极限伸展；
  2. **四指关节姿势（`finger_posture`）**：评估四指偏离功能中立位及关节背伸风险；
  3. **指间展张与协同（`splay_synergy`）**：评估指间撑开张力与无名指/小指分离（捕捉经典“小指托底”代偿）；
  4. **掌弓构型（`grip_arch`）**：评估手掌包络支撑与对掌抓握构型；
  5. **重心平衡与防倾覆力矩（`com_balance`）**：评估竖屏“头重脚轻”与横屏单手侧抓的横向悬臂倾覆力矩；
* **开箱即用**：内置 Gradio 交互网页（首次启动自动下载预训练 ONNX 权重，支持单图 21 关节绿/黄/红负荷热图诊断 + 批量上传导出 Excel/SPSS/R 可用 CSV）以及 **30–100 张实验室实拍主观评分小样本校准脚本**（`src/calibrate.py`）。

---

## 模型架构

```mermaid
flowchart LR
    A["单张 RGB 握持照片"] --> B["保持比例正方形填充 (224x224)"]
    B --> C["ConvNeXt-Pico 主干 (共 8.71M 参数)"]
    C --> D["共享 128 维语义瓶颈"]
    D --> E["6 项 0-10 舒适度评分（含重心平衡 CoM）"]
    D --> F["21 关节受压负荷热图 (0-1)"]
    D --> G["抗遮挡 21 关节 2D 透视骨架"]
    D --> H["3D 手部几何辅助监督（训练期）"]
    E --> I["可选：30-100 张实验室主观 RidgeCV 校准"]
```

---

## 基准测试（YOHO v0.3）

基于 **FreiHAND** 连续 250-pose 防泄漏分块划分训练 20 个 epoch（在线 65% 竖/横屏合成手机遮挡 + ±55° 旋转 + 50% 左右手原生镜像），未见手势验证集（含 50% 竖/横屏手机遮挡）表现如下：

| 指标 | YOHO v0.3 (`convnext_pico.d1_in1k`) |
| :--- | :---: |
| **参数量** | **8.71M** |
| **单文件 FP32 ONNX 体积** | **33.77 MB** |
| **纯 CPU 推理耗时（`onnxruntime`，免 PyTorch）** | **10.68 ms / 图（~94 FPS）** |
| **验证集 0–10 综合评分最佳 MAE** | **0.579**（Epoch 20：`0.582`） |
| **验证集重心倾覆力矩 MAE（`com_balance`）** | **0.551** |
| **排序相关性（Spearman ρ）** | **0.858** |
| **线性相关性（Pearson r）** | **0.860** |
| **最终训练 / 验证 Loss** | `1.988` / `1.796`（无过拟合） |

![YOHO v0.3 训练与验证曲线](assets/training_curves_v0_3.png)

---

## 0–10 分人因舒适度标尺

| 分数区间 | 评估等级 | 典型生物力学表现 |
| :--- | :--- | :--- |
| **8.0 – 10.0** | 非常舒适 | 接近手部功能中立位，机身重心均衡，各关节负荷分布自然 |
| **6.0 – 7.9** | 较舒适 | 存在轻度施力或轻微重心偏移，短时握持无明显负担 |
| **4.0 – 5.9** | 轻度不适 | 明显头重脚轻/侧向悬臂力矩、小指托底代偿或大拇指跨屏拉扯 |
| **0.0 – 3.9** | 明显不适 / 高风险 | 严重倾覆力矩、大拇指极限伸展或指关节背伸反折，长时使用易劳损 |

---

## 纯 CPU 快速运行（免装 PyTorch）

```bash
git clone https://github.com/feedseawave/YOHO.git
cd YOHO
pip install -r requirements-cpu.txt
python -m src.app
```

首次运行 `python -m src.app` 会自动从 [GitHub Releases (`v0.3.0`)](https://github.com/feedseawave/YOHO/releases/tag/v0.3.0)（并自动兜底 [Hugging Face Hub](https://huggingface.co/feedseawave/YOHO)）下载 `models/yoho_v0_3.onnx`（33.77 MB），随后浏览器打开 `http://127.0.0.1:7860` 即可体验单图即时诊断与批量实验照片导出 CSV。

如需手动指定本地权重路径：
```bash
python -m src.app --checkpoint path/to/yoho_v0_3.onnx
```

---

## 实验室小样本主观 0–10 分校准（可选）

收集 30–100 张实验室真机握持照与被试 0–10 主观打分（整理为 `lab_ratings.csv`，两列：`image_path,subjective_score`）：

```bash
python -m src.calibrate \
    --checkpoint models/yoho_v0_3.onnx \
    --csv lab_ratings.csv \
    --output lab_calibrator.json

python -m src.app \
    --checkpoint models/yoho_v0_3.onnx \
    --calibrator lab_calibrator.json
```

---

## Google Colab 一键复现训练

直接点击顶部 **Open in Colab** 徽章打开自包含笔记本 `colab_train_and_demo.ipynb`，或在任意 GPU 环境执行：

```bash
git clone https://github.com/feedseawave/YOHO.git
cd YOHO
bash scripts/train_colab_v3.sh
```

---

## 已知物理边界

* **单目接触力不可观**：仅凭单张正面 2D 照片，手指在机身侧后方悬空 2–5 毫米与轻轻贴靠边框在视觉上极其相似；若需精确识别虚握/接触力，建议结合侧面第二视角或压力薄膜传感器。
* **静态瞬时评估**：单张照片无法直接观测设备真实重量（如 150 g vs 260 g）及长时间持续握持带来的累积肌肉疲劳。

## 开源许可与引用

* **源码许可**：本项目全部源代码基于 [MIT License](LICENSE) 开源。
* **预训练权重声明**：基于 **FreiHAND**（Zimmermann et al., *ICCV 2019*）训练得到的权重遵循 FreiHAND 原协议，**仅限科研与非商业用途**。
