# 第一声鼓掌之后：零星几声还是掌声雷动？

概率论期末 Project 的**代码**：输入参数，输出统计数据与图像。
只依赖 Python + numpy + matplotlib，Windows / macOS / Linux 都能跑（不需要虚拟环境、不需要其它工具）。

## 一分钟看懂模型

观众坐成 `Lx × Ly` 的方阵，每人看得见以自己为中心、半径 `r` 的一小块方格（棋盘距离），
内圈恰好看得见 `D = (2r+1)² − 1` 人；贴墙的人看得见的人更少，越界不计（真实边界）。
第 0 轮只有坐在正中的带头者鼓掌；之后每个未鼓掌的人看见 `c` 人在拍，
就以 `g(c) = 1 − (1−q)^c` 独立跟拍；某一轮没人跟，过程就真的结束。

三条公式（对应教材 §2.3 / §5.1）：

| 结论 | 公式 |
|---|---|
| 一个人被说服的概率 | `g(c) = 1 − (1−q)^c` |
| 熄火概率（精确） | `P(S = m0) = (1−q)^W`，正中带头时 `W = m0·D` |
| 点火门槛（期望线性性） | `E[新增] = m0·D·q ≥ 1  ⟹  r* = (√(1 + 1/(m0q)) − 1) / 2` |

`q = 0.02`、`m0 = 1` 时 `r* = 3.07`：看得见周围三圈（48 人）就够；模拟的 50% 临界是 2.9。

## 跑起来（Windows 与 macOS/Linux 相同）

```bash
pip install -r requirements.txt      # 只有 numpy 和 matplotlib
python run.py                        # 用默认参数跑一遍
python run.py --help                 # 看全部参数
python run.py --fast                 # 抽样量缩到 1/10，几十秒出结果
```

常见改法：

```bash
python run.py --lx 41 --ly 27        # 换大厅长宽（座位数 = lx*ly）
python run.py --q 0.03               # 换传染力
python run.py --tau 0.3              # 换「雷动」的定义（终态人数 >= tau*N）
python run.py --m0 2                 # 两个带头者
python run.py --rs 1 2 3 4 5 6 8 10 --qs 0.01 0.02 0.05   # 换扫描网格
python run.py --no-plots             # 只算统计量
```

## 输出

```
results/key_numbers.json   全部统计量（唯一数据源）
results/phase.csv          q × r 的雷动概率相图
results/composition.csv    三种结局的占比随 r 的变化
results/table1.csv         解析值 vs 模拟值（含 95% 区间与误差）
results/robust.csv         三个大小不同的大厅（边界稳健性）
results/layout.csv         环形 vs 方形（同可见人数）
figures/fig1_hall.png      大厅与视野示意
figures/fig2_phase.png     相图 + 三种结局构成（主图）
figures/fig3_leaders.png   一个带头者 vs 两个
figures/fig4_sizes.png     终态人数分布
```

运行时还会在终端打印四张小表：运行参数、三条公式的解析值、三种结局占比、解析 vs 模拟对照。

## 文件

```
run.py                     唯一入口：解析参数 → 跑实验 → 出图 → 打印统计
src/applause/model.py      方形大厅 Grid（视野、边界度数、带头者）与蒙特卡洛引擎
src/applause/theory.py     三条公式与三种临界半径（闭式 / 整数扫描 / 有限大厅）
src/applause/experiments.py 相图、结局构成、对照表、边界与布局稳健性（写 results/）
src/applause/plots.py      出图
tests/test_theory.py       8 项自检（可选：pip install pytest 后运行 python -m pytest）
```

## 参考

[1] Granovetter M. Threshold Models of Collective Behavior. *AJS*, 1978, 83(6): 1420–1443.
[2] Watts D J. A simple model of global cascades on random networks. *PNAS*, 2002, 99(9): 5766–5771.
