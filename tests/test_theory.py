"""核验：三条解析式、边界修正与模拟必须一致，随机性必须可复现。

运行：python -m pytest -q（需要先 pip install pytest）
"""

from __future__ import annotations

import numpy as np

from applause.model import Grid, initial_state, ring
from applause.model import simulate
from applause.theory import (
    critical_r_closed,
    critical_r_hall,
    critical_r_scan,
    initial_increment,
    p_fizzle,
    visible_pairs,
    wilson_ci,
)

M = 20_000


def test_D_is_4r_r_plus_1() -> None:
    """内圈可见人数 D = (2r+1)^2-1 = 4r(r+1)，且等于"看得最全"的座位的度数。"""
    for r in (1, 2, 3, 4, 5, 6):
        g = Grid(31, 21, r)
        assert g.D == 4 * r * (r + 1) == (2 * r + 1) ** 2 - 1
        assert int(g.degree().max()) == g.D, f"r={r}: 最大度数应等于 D"


def test_dbar_closed_form() -> None:
    """平均可见人数的闭式必须与逐座位求和一致。"""
    for (lx, ly) in ((31, 21), (51, 33), (21, 15)):
        for r in (1, 2, 3, 4):
            g = Grid(lx, ly, r)
            assert abs(g.dbar - g.dbar_closed()) < 1e-9, f"{lx}x{ly} r={r}"
    # 闭环：l 越大，平均度越接近 D
    assert Grid(31, 21, 3).dbar < Grid(51, 33, 3).dbar < Grid(31, 21, 3).D


def test_counts_against_bruteforce() -> None:
    """可分离盒式求和必须与逐格暴力数数一致（含边界）。"""
    rng = np.random.default_rng(0)
    for (lx, ly, r) in ((7, 5, 1), (7, 5, 2), (6, 6, 3)):
        s = rng.random((3, lx, ly)) < 0.4
        got = Grid(lx, ly, r).counts(s)
        want = np.zeros_like(got)
        for i in range(lx):
            for j in range(ly):
                lo_i, hi_i = max(0, i - r), min(lx, i + r + 1)
                lo_j, hi_j = max(0, j - r), min(ly, j + r + 1)
                block = s[:, lo_i:hi_i, lo_j:hi_j]
                want[:, i, j] = block.sum(axis=(1, 2)) - s[:, i, j]
        assert np.array_equal(got, want), f"{lx}x{ly} r={r}"


def test_visible_pairs() -> None:
    """W = m0·D（带头的坐正中、两人相距 2r+1 时）；相邻两人 W = 2(D-1)。"""
    g = Grid(31, 21, 4)
    assert visible_pairs(g, 1) == g.D == 80
    assert visible_pairs(g, 2) == 2 * g.D == 160
    # 相邻两人：每人有 D 个观众，但其中一个是另一位带头人，被"未鼓掌者"筛掉
    s0 = np.zeros((1, 31, 21), dtype=bool)
    s0[0, 15, 10] = True
    s0[0, 16, 10] = True
    counts = g.counts(s0)
    assert int(counts[~s0].sum()) == 2 * (g.D - 1)
    # 环形（对照实验）：m0=2、r=2 时 W = m0(2r-m0+1) = 6
    assert visible_pairs(ring(200, 2), 2) == 6


def test_fizzle_formula_in_ci() -> None:
    """熄火概率 P(S=m0) = (1-q)^W 必须落在模拟的 95% 区间内。"""
    for r in (1, 3):
        g = Grid(31, 21, r)
        theory = p_fizzle(g, 1, 0.02)
        res = simulate(g, m0=1, q=0.02, M=M, seed=100 + r)
        k = int((res.final_size == 1).sum())
        lo, hi = wilson_ci(k, M)
        assert lo <= theory <= hi, f"r={r}: 理论 {theory:.4f} 不在 [{lo:.4f}, {hi:.4f}]"


def test_initial_increment_is_m0_D_q() -> None:
    """首轮期望新增 = m0·D·q（期望线性性），且与模拟均值一致。"""
    g = Grid(31, 21, 4)
    for m0 in (1, 2):
        theory = initial_increment(g, m0, 0.02)
        assert abs(theory - m0 * g.D * 0.02) < 1e-9
    res = simulate(g, m0=1, q=0.02, M=M, seed=7)
    se = res.first_round_new.std(ddof=1) / np.sqrt(M)
    assert abs(res.first_round_new.mean() - g.D * 0.02) < 4.0 * se


def test_critical_r_three_versions() -> None:
    """Q=0.02：闭式 3.07、整数扫描 4（D(3)q=0.96<1）、本大厅 3.36。"""
    assert abs(critical_r_closed(0.02) - 3.0707) < 1e-3
    assert abs(critical_r_closed(0.02, m0=2) - 2.0495) < 1e-3
    assert critical_r_scan(0.02) == 4
    assert critical_r_scan(0.05) == 2
    hall = critical_r_hall(0.02, 31, 21)
    assert critical_r_closed(0.02) < hall < critical_r_scan(0.02)


def test_reproducible() -> None:
    """同种子逐位一致，不同种子不同；r=0 时谁都看不见谁。"""
    g = Grid(31, 21, 2)
    a = simulate(g, m0=1, q=0.02, M=500, seed=42)
    b = simulate(g, m0=1, q=0.02, M=500, seed=42)
    c = simulate(g, m0=1, q=0.02, M=500, seed=43)
    assert np.array_equal(a.final_size, b.final_size)
    assert not np.array_equal(a.final_size, c.final_size)
    assert Grid(31, 21, 0).D == 0
    z = simulate(Grid(31, 21, 0), m0=1, q=0.02, M=50, seed=1)
    assert z.fizzle_rate() == 1.0
    assert initial_state(g, 1, 2).sum() == 2
