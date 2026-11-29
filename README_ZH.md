# YOHO — You Only Hold Once

**轻量级单图手持握持人因舒适度评估模型（0–10 分制 · 8.71M 参数 · 纯 CPU ~17 ms ONNX）**

[English](README.md) | **简体中文**

---

## 项目简介

**YOHO（You Only Hold Once）** 是面向**人因工程与工业设计研究**的轻量级纯视觉（非大语言模型）多任务神经网络：仅需**一张普通实拍照片**，即可在**普通 CPU 设备上免装 PyTorch 毫秒级（~15–21 ms/图）**评估用户握持手机、手柄、鼠标或手持设备时的舒适度。

### 核心特点
* **8.71M 超轻量参数 / ~33.8 MB 单文件 ONNX**：基于 `convnext_pico.d1_in1k` + 共享瓶颈多任务头，无需 GPU 即可在普通 CPU 设备上离线流畅运行；
* **抗黑色手机屏重度遮挡**：训练时引入物理级 **竖屏 + 横屏虚拟手机机身遮挡合成**、**±55° 手部旋转** 与 **左右手原生镜像对称**，在连 MediaPipe 都会漏检或骨骼深度塌陷的正面黑屏场景下，依然能“透视”屏幕追踪 21 个手部关节；
* **0–10 分制 + 5 维可解释生物力学拆解**：
  1. **大拇指负荷（`thumb`）**：评估 TMC/MCP 外展、屈伸、反折与跨掌极限伸展；
  2. **四指关节姿势（`finger_posture`）**：评估四指偏离功能中立位及关节背伸风险；
  3. **指间展张与协同（`splay_synergy`）**：评估指间撑开张力与无名指/小指分离（捕捉经典“小指托底”代偿）；
  4. **掌弓构型（`grip_arch`）**：评估手掌包络支撑与对掌抓握构型；
  5. **重心平衡与防倾覆力矩（`com_balance`）**：评估竖屏“头重脚轻”与横屏单手侧抓的横向悬臂倾覆力矩；
* **实验室开箱即用**：内置 Gradio 交互网页（单图 21 关节绿/黄/红负荷热图诊断 + 批量上传导出 Excel/SPSS/R 可用 CSV）以及 **30–100 张实验室实拍主观评分小样本校准脚本**（`src/calibrate.py`）。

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
python -m src.app --checkpoint models/yoho_v0_3.onnx
```

浏览器打开 `http://127.0.0.1:7860` 即可体验单图即时评估与批量实验照片导出 CSV。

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

## Google Colab 一键训练

```bash
git clone https://github.com/feedseawave/YOHO.git
cd YOHO
bash scripts/train_colab_v3.sh
```

或直接在 Google Colab 中打开仓库里的 `colab_train_and_demo.ipynb`（选 GPU 运行时）。

---

## 已知物理边界

* **单目接触力不可观**：仅凭单张正面 2D 照片，手指在机身侧后方悬空 2–5 毫米与轻轻贴靠边框在视觉上极其相似；若需精确识别虚握/接触力，建议结合侧面第二视角或压力薄膜传感器。
* **静态瞬时评估**：单张照片无法直接观测设备真实重量（如 150 g vs 260 g）及长时间持续握持带来的累积肌肉疲劳。

## 开源许可与引用

* **源码许可**：本项目全部源代码基于 [MIT License](LICENSE) 开源。
* **预训练权重声明**：基于 **FreiHAND**（Zimmermann et al., *ICCV 2019*）训练得到的权重遵循 FreiHAND 原协议，**仅限科研与非商业用途**。
