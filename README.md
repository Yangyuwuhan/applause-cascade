# 第一声鼓掌之后：零星几声还是掌声雷动？

## 模型

观众坐成 `Lx × Ly` 的方阵，每人看得见以自己为中心、半径 `r` 的一小块方格，
内圈恰好看得见 `D = (2r+1)² − 1` 人；贴墙的人看得见的人更少。
模型假设第 0 轮只有坐在正中的带头者鼓掌；之后每个未鼓掌的人看见 `c` 人在拍，
就以 `g(c) = 1 − (1−q)^c` 独立跟拍；某一轮没人跟，模拟结束。

随机试验是 `N` 名观众按轮次各自决定「拍／不拍」；`X_t` 是第 `t` 轮鼓掌人数，
终态人数 `S`，持续轮数 `T`。三种结局：熄火 `S = m0`、寥寥几人 `m0 < S < τN`、
掌声雷动 `S ≥ τN`。

## 参数定义

| 参数 | 含义 | 默认值 |
|---|---|---|
| `--lx` `--ly` | 大厅横向、纵向座位数，人数 `N = lx·ly` | 31 / 21（651 座） |
| `--m0` | 带头人数，1 或 2（两人相距 `2r+1` 座，视野不重叠） | 1 |
| `--q` | 传染力：一个鼓掌声说服你的概率 | 0.02 |
| `--tau` | 「雷动」阈值：终态人数 `≥ tau·N` 记为雷动 | 0.5 |
| `--seed` | 随机种子，同种子结果可复现 | 20261201 |
| `--rs` | 可见半径扫描，必须包含 1 2 3 4 8 | 1 2 3 4 5 6 8 10 |
| `--qs` | 传染力扫描，`--q` 会自动并入 | 0.01 0.02 0.03 0.05 0.08 0.12 |
| `--fast` | 抽样量缩到 1/10，调参用 | 关 |
| `--no-plots` | 只算统计量，不出图 | 关 |
| `--dpi` | 出图分辨率 | 200 |

## 运行

```bash
pip install -r requirements.txt
python run.py                        # 用默认参数跑一遍
python run.py --help                 # 看全部参数
python run.py --fast                 # 抽样量缩到 1/10
```

修改参数：

```bash
python run.py --lx 41 --ly 27        # 换大厅长宽（座位数 = lx*ly）
python run.py --q 0.03               # 换传染力
python run.py --tau 0.3              # 换「雷动」的定义（终态人数 >= tau*N）
python run.py --m0 2                 # 两个带头者
python run.py --seed 114514          # 换随机种子（任何整数，同种子结果可复现）
python run.py --rs 1 2 3 4 5 6 8 10 --qs 0.01 0.02 0.05   # 换扫描网格
python run.py --no-plots             # 只算统计量
```

## 文档

- [模型详解](docs/模型详解.md)：三条公式、临界半径、边界处理与常见误解
- [问答清单](docs/问答清单.md)：答辩用的一页问答
- 默认结果：[docs/results](docs/results/) 与 [docs/figures](docs/figures/)

## 交付产物

仓库里已经存了一份**默认参数**（31×21 座、q = 0.02、1 人带头、种子 20261201）的运行结果，
放在 `docs/results/` 与 `docs/figures/`，可以直接打开看，不必先跑；换参数重跑会覆盖这两目录。

代码产出：

| 文件 | 内容 |
|---|---|
| `docs/results/key_numbers.json` | 全部统计量（唯一数据源） |
| `docs/results/phase.csv` | `q × r` 的雷动概率相图 |
| `docs/results/composition.csv` | 三种结局的占比随 `r` 的变化 |
| `docs/results/table1.csv` | 解析值 vs 模拟值（95% 区间、相对误差、样本量） |
| `docs/results/robust.csv` | 三个不同大小大厅的边界对照 |
| `docs/results/layout.csv` | 环形与方形在相同可见人数下的对照 |
| `docs/figures/fig1_hall.png` | 大厅与视野示意 |
| `docs/figures/fig2_phase.png` | 相图 + 三种结局构成（主图） |
| `docs/figures/fig3_leaders.png` | 一个带头者 vs 两个 |
| `docs/figures/fig4_sizes.png` | 终态人数分布 |

终端同时打印四张小表：运行参数、三条公式的解析值、三种结局占比、解析 vs 模拟对照。
