# rs-MNIST

用 Rust + [Burn](https://burn.dev) 框架从零实现 MNIST 手写数字识别，支持训练、推理（原生 / ONNX Runtime）以及 ONNX 模型导出。

## 项目结构

```
rs-MNIST/
├── src/
│   ├── main.rs          # 入口，子命令路由
│   ├── data.rs          # MNIST 数据批处理
│   ├── model.rs         # CNN 模型定义
│   ├── training.rs      # 训练配置与 LearnerBuilder
│   ├── infer.rs         # 原生 burn 推理
│   ├── infer_v2.rs      # ONNX Runtime 推理
│   └── export.rs        # 权重导出（NamedMpk）
├── convert_to_onnx.py   # Python：burn 权重 → ONNX
├── artifacts/           # 训练产物（自动生成）
│   ├── model.mpk        # 训练好的模型权重
│   ├── mnist.onnx       # 导出的 ONNX 模型
│   └── checkpoint/      # 每 epoch 的 checkpoint
└── .venv/               # Python 虚拟环境
```

## 环境依赖

### Rust

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

### Python（仅导出 ONNX 需要）

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch msgpack numpy onnx
```

---

## 模型架构

```
输入 [N, 1, 28, 28]
  │
  ├─ Conv2d(1→8, 3×3)  + Dropout + ReLU
  ├─ Conv2d(8→16, 3×3) + Dropout + ReLU
  ├─ AdaptiveAvgPool2d(8×8)
  ├─ Flatten → [N, 1024]
  ├─ Linear(1024→256)  + Dropout + ReLU
  └─ Linear(256→10)
       │
      Logits [N, 10]
```

---

## 快速上手

### 1. 训练

```bash
cargo run --release
```

训练 10 个 epoch，产物保存到 `artifacts/`：
- `artifacts/model.mpk` — 最终模型权重
- `artifacts/checkpoint/` — 每 epoch checkpoint
- `artifacts/config.json` — 超参配置

训练过程中会实时显示 Loss / Accuracy 曲线。

> **提示：** 始终使用 `--release`，dev 模式未开启向量化，速度慢 20~50 倍。

---

### 2. 原生推理（burn 后端）

```bash
# 推理默认图片 9.png
cargo run --release infer 9.png

# 推理任意图片
cargo run --release infer /path/to/your/digit.png
```

**输出示例：**
```
加载模型：artifacts/model
加载图片：9.png

── 推理结果 ─────────────────────────────
  预测数字：9  (置信度 55.3%)

── 各类别概率 ──────────────────────────
  0:                                          0.1%  (logit -4.195)
  ...
  9: ######################                   55.3%  (logit +2.751) ←
```

---

### 3. 导出 ONNX

**Step 1**：（可选）用 Rust 导出 NamedMpk 格式权重
```bash
cargo run --release export
# 输出到 artifacts/weights/
```

**Step 2**：用 Python 将权重转为 ONNX
```bash
source .venv/bin/activate
python3 convert_to_onnx.py
# 输出：artifacts/mnist.onnx
```

---

### 4. ONNX Runtime 推理（Rust）

需要先完成 Step 2 生成 `artifacts/mnist.onnx`。

```bash
cargo run --release infer_v2 9.png
```

与原生推理输出格式相同，底层使用 [ort](https://crates.io/crates/ort)（ONNX Runtime Rust 绑定）驱动。

---

## 图片格式说明

推理时支持任意 PNG 图片，程序会自动处理：

| 处理步骤 | 说明 |
|---|---|
| 读取 | 支持 RGB / RGBA / 灰度 |
| 转灰度 | 自动转换 |
| 缩放 | resize 到 28×28（Lanczos3） |
| 反色 | 黑字白底 → 白字黑底（MNIST 格式） |
| 归一化 | 像素值 / 255 → [0, 1] |

---

## 子命令总览

```bash
cargo run --release [命令] [参数]
```

| 命令 | 说明 | 参数 |
|---|---|---|
| （默认）| 训练模型 | — |
| `infer` | burn 原生推理 | `<图片路径>` |
| `infer_v2` | ONNX Runtime 推理 | `<图片路径>` |
| `export` | 导出 NamedMpk 权重 | — |

---

## 依赖说明

| crate | 用途 |
|---|---|
| `burn 0.16` | 训练框架，NdArray CPU 后端 |
| `image 0.25` | PNG 读取与预处理 |
| `ort 2.x` | ONNX Runtime Rust 绑定 |
| `ndarray 0.17` | ONNX 推理时的张量容器 |
