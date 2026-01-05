# ICS (Invariant Causal Solver) v0.1

一个神经符号混合流水线，用于在多源噪音/伪相关数据中提取稳定的“物理元规则”，并在新环境中泛化预测。

## 目录结构

- `ics/`：核心代码（Module 0-3）
- `data/`：数据（可选：保存生成的数据）
- `outputs/`：运行输出（门控结果、PySR 输出、预测结果等）
- `main.py`：一键串联执行入口

## 环境与依赖

建议使用你已有的 `meta` conda 环境：

```bash
conda activate meta
pip install -r requirements.txt
```

PySR 依赖 Julia。若你没有激活 conda 环境而是直接用某个 python 执行，可能会触发 `PermissionError`（juliapkg 默认把 Julia 环境写到不可写目录）。本项目会默认将 Julia 项目目录写到 `outputs/julia_env/`，也可手动指定：

```bash
set PYTHON_JULIAPKG_PROJECT=D:\pythonProject\MetaFinder\outputs\julia_env
```

## 运行

```bash
python main.py
```

常用参数：

```bash
python main.py --epochs 2000 --lambda-reg 0.05 --pysr-iterations 50
```

如果只想先验证 STG 门控（跳过 PySR）：

```bash
python main.py --skip-sr
```

## 预期现象

- Module 1：`x0, x1` 的门控值接近 1；陷阱变量 `x2` 与噪音 `x3, x4` 接近 0（阈值可调）。
- Module 2：应发现接近 `3*x0^2 + 5*sin(x1)` 的表达式（允许有轻微偏差）。
- Module 3：在环境 C（OOD 分布）上依然能给出合理预测。

