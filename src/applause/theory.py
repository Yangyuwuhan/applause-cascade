"""解析结果：全部是纯函数，不含随机数。

1. 一个人跟着拍的概率      g(c) = 1 - (1-q)^c
2. 最终只有带头者拍的概率  P(S=m0) = (1-q)^W
3. 第一轮的期望新增人数    E[新增] = m0 D q
   于是“能涨起来”的门槛是 m0 D q >= 1；贴墙的人看得少，
   把 D 换成全场平均可见人数 d̄ 就得到有限大厅的临界半径。
"""

from __future__ import annotations

import math

import numpy as np

from .model import Grid, Structure, initial_state, ring


def infection_prob(c, q):
    """g(c) = 1 - (1-q)^c：看见 c 个人在拍时，自己跟着拍的概率。"""
    return 1.0 - (1.0 - q) ** np.asarray(c, dtype=np.float64)


def seed_state(structure: Structure, m0: int, positions=None) -> np.ndarray:
    """第 0 轮只有 m0 名带头者鼓掌的确定性状态（形状 (1, *shape)）。"""
    return initial_state(structure, m0, 1, positions)


def visible_pairs(structure: Structure, m0: int, positions=None) -> int:
    """W(m0)：所有"带头者—未鼓掌者"可见对的个数。

    每一位未鼓掌者看到的带头者数，加起来就是 W。注意不能把带头者自己算进去
    ——这是最容易数错的一步。方形大厅里正中带头者、两人相距 2r+1 座时
    W = m0 · D，其中 D = 4r(r+1) 是内圈可见人数。
    """
    s0 = seed_state(structure, m0, positions)
    counts = structure.counts(s0)
    return int(counts[~s0].sum())


def p_fizzle(structure: Structure, m0: int, q: float, positions=None) -> float:
    """精确式：最终只有带头者在拍的概率 P(S=m0) = (1-q)^W。

    W 只取决于"带头者被多少人看得见"，所以把带头者从正中挪到角落时，
    公式自动从 (1-q)^D 变成 (1-q)^{角落度数}——边界在这一条里被精确处理。
    """
    return float((1.0 - q) ** visible_pairs(structure, m0, positions))


def initial_increment(structure: Structure, m0: int, q: float, positions=None) -> float:
    """第一轮期望新增人数 E[新增] = Σ_{未鼓掌者} [1-(1-q)^{c_i}]。

    这是"条件期望 + 期望线性性"的直接应用：不用管各人之间是否相关，
    把每个人的感染概率加起来就是新增人数的期望。
    单人带头时每个人的 c_i 只能是 0 或 1，所以和恰好等于 W·q = D·q。
    """
    s0 = seed_state(structure, m0, positions)
    counts = structure.counts(s0)
    return float(infection_prob(counts[~s0], q).sum())


def critical_r_scan(q: float, m0: int = 1, lx: int = 101, ly: int = 101,
                    r_max: int = 40) -> int | None:
    """精确门槛：使第一轮期望新增 >= 1 的最小整数可见半径。"""
    if q <= 0:
        return None
    for r in range(1, r_max + 1):
        if initial_increment(Grid(lx, ly, r), m0, q) >= 1.0 - 1e-12:
            return r
    return None


def critical_r_closed(q: float, m0: int = 1) -> float:
    """无穷大厅的闭式门槛：m0 · 4 r(r+1) · q = 1  =>

        r* = ( sqrt(1 + 1/(m0 q)) - 1 ) / 2

    q=0.02、m0=1 时约 3.07；m0=2 时约 2.05。
    """
    if q <= 0:
        return float("inf")
    a = 1.0 / (m0 * q)
    return (math.sqrt(1.0 + a) - 1.0) / 2.0


def dbar_real(r: float, lx: int, ly: int) -> float:
    """把平均可见人数写成半径的连续函数（解临界半径时用，允许小数 r）。"""
    ax = (2 * r + 1) - r * (r + 1) / lx
    ay = (2 * r + 1) - r * (r + 1) / ly
    return ax * ay - 1.0


def critical_r_hall(q: float, lx: int, ly: int, m0: int = 1,
                    lo: float = 1e-6, hi: float | None = None) -> float | None:
    """有限大厅的临界半径：解 m0 · q · d̄(r) = 1（二分法）。

    返回 None 表示"该 q 连看得见全场都涨不起来"，即方程在有效域内无解。

    这是"把 D 换成全场平均可见人数"的一阶估计：贴墙的人看得少，
    级联在边缘处更容易断，所以临界比无穷大厅的门槛高一点。
    """
    if q <= 0:
        return float("inf")
    if hi is None:
        # dbar_real 的闭式只在 r <= (min(Lx,Ly)-1)/2（即 L >= 2r+1）时成立
        hi = 0.5 * (min(lx, ly) - 1) - 1e-9
    f = lambda r: m0 * q * dbar_real(r, lx, ly) - 1.0
    if hi <= lo:
        raise ValueError(f"大厅 {lx}×{ly} 太小，算不出一阶临界半径")
    if f(hi) < 0:
        # 闭式的有效域内没有根：改用精确度数逐圈扫描（此时 2r+1 已超过短边）
        for rr in range(1, max(lx, ly)):
            if m0 * q * Grid(lx, ly, rr).dbar >= 1.0:
                return float(rr)
        return None
    a, b = lo, hi
    for _ in range(200):
        m = 0.5 * (a + b)
        if f(m) < 0:
            a = m
        else:
            b = m
    return 0.5 * (a + b)


def wilson_ci(k: int, M: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson 95% 区间：小概率事件下也比 Wald 区间可靠（不会越出 [0,1]）。"""
    if M <= 0:
        raise ValueError("M 必须为正")
    p = k / M
    denom = 1.0 + z * z / M
    centre = (p + z * z / (2 * M)) / denom
    half = z * math.sqrt(p * (1 - p) / M + z * z / (4 * M * M)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


__all__ = [
    "infection_prob",
    "seed_state",
    "visible_pairs",
    "p_fizzle",
    "initial_increment",
    "critical_r_scan",
    "critical_r_closed",
    "critical_r_hall",
    "dbar_real",
    "wilson_ci",
    "ring",
]
