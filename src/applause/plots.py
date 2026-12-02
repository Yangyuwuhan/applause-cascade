"""出图：中文标注，全部输出 PNG。

    fig1_hall     方形大厅与视野示意（内圈看得见 (2r+1)^2-1 人，贴墙的人少几个）
    fig2_phase    两面板主图：q × r 的雷动概率相图（含解析门槛线）+ 三种结局的构成
    fig3_leaders  一个带头者 vs 两个
    fig4_sizes    终态人数分布
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

FIG_DIR = Path(__file__).resolve().parents[2] / "docs" / "figures"

INK = "#1b1b1b"
RED = "#b5312f"
ORANGE = "#e08a3c"
BLUE = "#2f5d8a"
GREY = "#b9b3aa"


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
                            "PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 6.6,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def _save(fig, name: str, dpi: int = 200) -> list[str]:
    """只输出 PNG。"""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p = FIG_DIR / f"{name}.png"
    fig.savefig(p, dpi=dpi)
    plt.close(fig)
    return [str(p)]


# --------------------------------------------------------------------------- 相图 + 构成
def fig_main(phase: dict, comp: dict, r_star_inf, r_star_hall,
             name: str = "fig2", width: float = 7.45, dpi: int = 300) -> list[str]:
    """主图：左＝相图（含两条解析门槛线），右＝三种结局的构成。"""
    setup_style()
    qs = np.array(phase["q"], dtype=float)
    rs = np.array(phase["r"], dtype=float)
    P = np.asarray(phase["p_thunder"], dtype=float)
    ny, nx = P.shape

    fig = plt.figure(figsize=(width, 3.18))
    ax1 = fig.add_axes([0.072, 0.205, 0.395, 0.685])
    cax = fig.add_axes([0.479, 0.205, 0.012, 0.685])
    ax2 = fig.add_axes([0.610, 0.205, 0.352, 0.685])

    mesh = ax1.pcolormesh(np.arange(nx + 1) - 0.5, np.arange(ny + 1) - 0.5, P,
                          cmap="Blues", vmin=0.0, vmax=1.0,
                          edgecolors="white", linewidth=0.7)
    for i in range(ny):
        for j in range(nx):
            v = P[i, j]
            if v > 0.004:
                ax1.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.0,
                         color="white" if v > 0.55 else "#3a3a3a")
    ax1.contour(np.arange(nx), np.arange(ny), P, levels=[0.5],
                colors=RED, linewidths=1.3, linestyles="-")

    # 解析门槛线：无穷大厅 r*_inf，以及把 D 换成平均可见人数 d̄ 的 r*_hall
    y_inf = np.interp(r_star_inf, rs, np.arange(ny))
    y_hall = np.interp(r_star_hall, rs, np.arange(ny))
    xs = np.arange(nx)
    ax1.plot(xs, y_hall, ls=":", lw=1.2, color="#5a5a5a")
    ax1.plot(xs, y_inf, ls="--", lw=1.1, color="#222222")
    ax1.text(0.02, 0.015,
             "红线 $P=0.5$ 等值线（模拟）\n"
             "黑虚线 解析门槛（无穷大厅）／灰点线 $D\\to\\bar d$",
             transform=ax1.transAxes, fontsize=5.3, va="bottom", ha="left",
             linespacing=1.2, color="#333333",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="white",
                       edgecolor="none", alpha=0.93))

    ax1.set_xticks(range(nx))
    ax1.set_xticklabels([f"{q:g}" for q in qs])
    ax1.set_yticks(range(ny))
    ax1.set_yticklabels([f"{r:g}" for r in rs])
    ax1.set_xlabel("传染力 $q$", labelpad=2)
    ax1.set_ylabel("可见半径 $r$", labelpad=2)
    ax1.set_title(f"(a) 雷动概率相图（{phase['N']} 座，每格 {phase['M']} 次）", pad=4)
    for sp in ax1.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(mesh, cax=cax)
    cb.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
    cb.ax.tick_params(labelsize=5.8, length=2, pad=1)
    cb.ax.set_title("$P(S\\geq0.5N)$", fontsize=6.2, pad=3)

    x = np.arange(len(comp["r"]))
    p_f = np.asarray(comp["p_fizzle"])
    p_h = np.asarray(comp["p_handful"])
    p_t = np.asarray(comp["p_thunder"])
    ax2.bar(x, p_f, width=0.72, color=GREY, edgecolor="white", linewidth=0.5)
    ax2.bar(x, p_h, width=0.72, bottom=p_f, color=ORANGE, edgecolor="white", linewidth=0.5)
    ax2.bar(x, p_t, width=0.72, bottom=p_f + p_h, color=RED, edgecolor="white", linewidth=0.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{r:g}" for r in comp["r"]])
    ax2.set_xlim(-0.55, len(x) - 0.45)
    ax2.set_ylim(0, 1.0)
    ax2.set_xlabel("可见半径 $r$", labelpad=2)
    ax2.set_ylabel("结局占比", labelpad=2)
    ax2.set_title(f"(b) 三种结局的构成（q={comp['q']:g}，每点 {comp['M']} 次）", pad=4)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)

    # 在“寥寥几人”最多的那根柱子上直接标注三类结局（省掉图例）
    xr = int(np.argmax(p_h))
    base = 0.0
    for h, txt, col in ((p_f[xr], "熄火", "#3b3b3b"),
                        (p_h[xr], "寥寥几人", "white"),
                        (p_t[xr], "雷动", "white")):
        if h > 0.08:
            ax2.text(xr, base + h / 2, txt, rotation=90, ha="center", va="center",
                     fontsize=5.9, color=col)
        base += h
    return _save(fig, name, dpi=dpi)


# --------------------------------------------------------------------------- 大厅示意
def fig_schematic(name: str = "schematic", n: int = 9, r: int = 2,
                  dpi: int = 300) -> list[str]:
    """方形大厅示意：正中带头者 + 他能看见的 (2r+1)^2-1 个座位，贴墙的座位看得少。"""
    setup_style()
    fig, ax = plt.subplots(figsize=(3.6, 3.35))
    cx, cy = n // 2, n // 2
    on_edge = lambda i, j: i in (0, n - 1) or j in (0, n - 1)
    in_win = lambda i, j: abs(i - cx) <= r and abs(j - cy) <= r

    for i in range(n):
        for j in range(n):
            if (i, j) == (cx, cy):
                continue
            if in_win(i, j):
                ax.scatter(i, j, s=120, facecolor="#fdf1e3", edgecolor=ORANGE,
                           linewidth=1.5, zorder=3)
            elif on_edge(i, j):
                ax.scatter(i, j, s=52, facecolor="white", edgecolor=GREY,
                           linewidth=0.8, linestyle="--", zorder=2)
            else:
                ax.scatter(i, j, s=72, facecolor="white", edgecolor="#6f6a63",
                           linewidth=0.7, zorder=2)

    ax.add_patch(Rectangle((cx - r - 0.42, cy - r - 0.42), 2 * r + 0.84, 2 * r + 0.84,
                           fill=False, edgecolor=ORANGE, lw=1.0, zorder=1))
    ax.scatter(cx, cy, s=170, color=RED, edgecolor="white", linewidth=1.1, zorder=4)

    # 图例放在网格下方，避免箭头穿过座位
    ax.scatter(0.2, -0.85, s=140, color=RED, edgecolor="white", linewidth=1.0, zorder=4)
    ax.text(0.55, -0.85, "带头者（1 人）", fontsize=6.9, va="center", color=RED)
    ax.scatter(0.2, -1.45, s=100, facecolor="#fdf1e3", edgecolor=ORANGE,
               linewidth=1.4, zorder=3)
    ax.text(0.55, -1.45, f"看得见的 {4 * r * (r + 1)} 人（$r={r}$）",
            fontsize=6.9, va="center", color=ORANGE)
    ax.scatter(0.2, -2.05, s=44, facecolor="white", edgecolor=GREY,
               linewidth=0.8, linestyle="--", zorder=2)
    ax.text(0.55, -2.05, "贴墙的座位：看得见的人少几个", fontsize=6.9,
            va="center", color="#5c5852")

    ax.set_xlim(-0.65, n - 0.35)
    ax.set_ylim(-2.45, n - 0.35)
    ax.set_aspect("equal")
    ax.axis("off")
    return _save(fig, name, dpi=dpi)


# --------------------------------------------------------------------------- 其它两张
def fig_leader(leader: dict, name: str = "fig_leader", dpi: int = 300) -> list[str]:
    """r=3 时 1 人与 2 人带头的雷动概率对照。"""
    setup_style()
    rows = leader["rows"]
    m0s = [r["m0"] for r in rows]
    p = np.array([r["p"] for r in rows])
    lo = p - np.array([r["ci_lo"] for r in rows])
    hi = np.array([r["ci_hi"] for r in rows]) - p
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    ax.bar(np.arange(len(m0s)), p, width=0.5, color=BLUE, edgecolor="white")
    ax.errorbar(np.arange(len(m0s)), p, yerr=[lo, hi], fmt="none", ecolor=INK,
                elinewidth=0.9, capsize=3)
    for i, v in enumerate(p):
        ax.text(i, v + 0.03, f"{v:.2f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(np.arange(len(m0s)))
    ax.set_xticklabels([f"$m_0$={m} 人" for m in m0s])
    ax.set_ylim(0, max(p) * 1.35)
    ax.set_ylabel("雷动概率 $P(S\\geq0.5N)$")
    ax.set_xlabel("带头人数 $m_0$")
    ax.set_title(f"r={leader['r']} 时多带一个人（q={leader['q']:g}）", pad=4)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return _save(fig, name, dpi=dpi)


def fig_size_dist(runs: dict, n_seats: int | None = None,
                  name: str = "fig_size_dist", dpi: int = 300) -> list[str]:
    """不同 r 下终态规模的分布（对数横轴）。"""
    setup_style()
    top = int(n_seats or max(int(np.max(S)) for S in runs.values()))
    edges = [0.5, 1.5, 2.5]
    while edges[-1] * 2 < top:
        edges.append(edges[-1] * 2)
    edges.append(top + 0.5)
    edges = np.array(edges)
    fig, ax = plt.subplots(figsize=(4.9, 2.8))
    palette = [GREY, ORANGE, RED, BLUE]
    for k, label in enumerate(runs.keys()):
        S = np.asarray(runs[label])
        counts, _ = np.histogram(S, bins=edges)
        freq = counts / counts.sum()
        centres = np.sqrt(edges[:-1] * edges[1:])
        ax.step(centres, freq, where="mid", label=f"{label}（中位数 {np.median(S):.0f}）",
                color=palette[k % len(palette)], lw=1.4)
    ax.set_xscale("log")
    ax.axvline(0.5 * top, color=INK, lw=0.8, ls="--")
    ax.text(0.5 * top * 1.08, 0.72, "雷动阈值 0.5N", fontsize=6.6, color=INK)
    ax.set_xlabel("终态鼓掌人数 $S$（对数刻度）")
    ax.set_ylabel("频率")
    ax.set_title(f"同一句带头：多数止步于个位数，少数直接引爆（N={top}）", pad=4)
    ax.legend(frameon=False, fontsize=6.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return _save(fig, name, dpi=dpi)


# --------------------------------------------------------------------------- 统一入口
def figure_all(kn: dict, params, out_dir=None, dpi: int = 200) -> list[str]:
    """根据一次运行的统计结果生成全部图（相图+构成、大厅示意、双带头者、终态分布）。"""
    import numpy as _np

    from .theory import critical_r_closed, critical_r_hall
    from .model import simulate

    global FIG_DIR
    if out_dir is not None:
        FIG_DIR = Path(out_dir)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    qs = [float(q) for q in kn["phase"]["q"]]
    r_star_inf = [critical_r_closed(q) for q in qs]
    r_star_hall = [critical_r_hall(q, params.lx, params.ly) or float("inf") for q in qs]

    paths: list[str] = []
    paths += fig_main(kn["phase"], kn["composition"], r_star_inf, r_star_hall,
                      name="fig2_phase", dpi=dpi)
    paths += fig_schematic(name="fig1_hall", dpi=dpi)
    paths += fig_leader(kn["leader_check"], name="fig3_leaders", dpi=dpi)

    runs = {}
    for r in (2, 3, 4):
        res = simulate(params.grid(r), m0=1, q=params.q_line, M=min(params.m_comp, 4000),
                       seed=params.seed + 11 * r)
        runs[f"r={r}"] = res.final_size
    paths += fig_size_dist(runs, n_seats=params.N, name="fig4_sizes", dpi=dpi)
    return [p for p in paths if p.endswith(".png")]
