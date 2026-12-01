"""模型与模拟：方形大厅里的掌声级联（唯一随机入口，固定种子可复现）。

方形大厅 Lx × Ly 个座位；每人看得见以自己为中心、半径 r 的一小块方格（棋盘距离），
内圈恰好看得见 D = (2r+1)^2 - 1 人；贴墙的人看得见的人更少，越界不计（真实边界）。

规则：第 0 轮只有坐在正中的带头者鼓掌；之后未鼓掌者看见 c 人在拍，
就以 g(c) = 1-(1-q)^c 独立跟拍；某一轮没人新增，过程结束。
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np


class Structure:
    """座位结构的公共接口：形状、带头者位置、邻居计数。"""

    shape: tuple[int, ...]

    @property
    def N(self) -> int:                      # 观众数
        return int(np.prod(self.shape))

    def seed_indices(self, m0: int) -> list[int]:
        raise NotImplementedError

    def counts(self, s: np.ndarray) -> np.ndarray:
        raise NotImplementedError


# --------------------------------------------------------------------------- 方形大厅
@dataclass(frozen=True)
class Grid(Structure):
    """方形大厅。lx 横向座位数、ly 纵向座位数、r 方形视野半径。"""

    lx: int
    ly: int
    r: int

    def __post_init__(self) -> None:
        if self.lx < 1 or self.ly < 1:
            raise ValueError("大厅长宽必须 >= 1")
        if not (0 <= self.r < max(self.lx, self.ly)):
            raise ValueError("视野半径要求 0 <= r < max(lx, ly)")

    # 形状与人数 -----------------------------------------------------------
    @property
    def shape(self) -> tuple[int, int]:
        return (self.lx, self.ly)

    @property
    def D(self) -> int:
        """内圈的人看得见多少人（不含本人）；r 大到看得见全场时取 N-1。"""
        return int(min((2 * self.r + 1) ** 2 - 1, self.N - 1))

    # 度数 -----------------------------------------------------------------
    def axis_degree(self, n: int) -> np.ndarray:
        """沿长度 n 的一个方向上，"看得见（含本人）"的座位数。"""
        idx = np.arange(n)
        return np.minimum(idx, self.r) + np.minimum(n - 1 - idx, self.r) + 1

    def degree(self) -> np.ndarray:
        """每个座位实际看得见的座位数（贴墙的少），形状 (lx, ly)。"""
        return np.outer(self.axis_degree(self.lx), self.axis_degree(self.ly)) - 1

    @property
    def dbar(self) -> float:
        """全场平均可见人数（数值版，逐座位求和）。"""
        return float(self.degree().mean())

    def dbar_closed(self) -> float:
        """平均可见人数的闭式（L >= 2r+1 时成立）：

            d̄ = [(2r+1) - r(r+1)/Lx] · [(2r+1) - r(r+1)/Ly] - 1

        两个方括号各自是"沿一个方向平均看得见几个座位"，
        越界扣掉的正是 r(r+1)/L 这一项，所以边界效应是 O(r/L)。
        """
        ax = (2 * self.r + 1) - self.r * (self.r + 1) / self.lx
        ay = (2 * self.r + 1) - self.r * (self.r + 1) / self.ly
        return float(ax * ay - 1.0)

    # 带头者 ---------------------------------------------------------------
    def leaders(self, m0: int = 1) -> list[tuple[int, int]]:
        """带头者的座位。m0=1 坐正中；m0=2 时两人相距 2r+1 座，保证视野不重叠。

        m0 只支持 1 和 2：设更多带头者需要为它们设计互不重叠的布局，属未实现范围。
        大厅太窄放不下 2r+1 的间距时，退回"两墙之间的最远端"并给出 warning——
        此时两人的视野会重叠，公式里必须用 visible_pairs 精确算 W，不能直接用 m0·D。
        """
        if m0 not in (0, 1, 2):
            raise ValueError(f"本模型只支持 m0 ∈ {{1,2}}，收到 m0={m0}")
        if m0 <= 1:
            return [(self.lx // 2, self.ly // 2)]
        cx, cy = self.lx // 2, self.ly // 2
        sep = 2 * self.r + 1
        if cx + sep <= self.lx - 1:
            return [(cx, cy), (cx + sep, cy)]
        if cy + sep <= self.ly - 1:
            return [(cx, cy), (cx, cy + sep)]
        pair = [(0, cy), (self.lx - 1, cy)] if self.lx >= self.ly else [(cx, 0), (cx, self.ly - 1)]
        if pair[0] == pair[1]:
            raise ValueError(f"大厅太小（{self.lx}×{self.ly}, r={self.r}），放不下两个不同的带头者")
        warnings.warn(
            f"大厅 {self.lx}×{self.ly} 放不下相距 2r+1={sep} 的两个座位，"
            f"带头者退回到 {pair}，视野可能重叠：W 请用 visible_pairs 计算，不要用 m0*D",
            RuntimeWarning, stacklevel=2,
        )
        return pair

    def leaders_disjoint(self, m0: int = 1) -> bool:
        """当前大厅能否让 m0 名带头者彼此视野不重叠（这时才有 W = m0·D）。"""
        pos = self.leaders(m0)
        for a in range(len(pos)):
            for b in range(a + 1, len(pos)):
                if max(abs(pos[a][0] - pos[b][0]), abs(pos[a][1] - pos[b][1])) <= 2 * self.r:
                    return False
        return True

    def seed_indices(self, m0: int) -> list[int]:
        m0 = min(max(int(m0), 0), self.N)
        return [i * self.ly + j for i, j in self.leaders(m0)[:m0]]

    # 邻居计数 -------------------------------------------------------------
    def counts(self, s: np.ndarray) -> np.ndarray:
        """s: (M, lx, ly) 布尔 -> (M, lx, ly) 整数：看得见的已鼓掌人数（不含本人）。

        二维方格求和 = 先按行做一维窗口和、再按列做一维窗口和；
        两次都是前缀和相减，所以每轮 O(N)，与 r 无关。
        """
        return _box_sum(np.asarray(s, dtype=np.int32), self.r) - s

    def label(self) -> str:
        return f"方形 {self.lx}×{self.ly}（r={self.r}，内圈可见 {self.D} 人）"


def _box_sum(a: np.ndarray, r: int) -> np.ndarray:
    """(M, A, B) 的 (2r+1)×(2r+1) 窗口和（越界补 0 = 真实边界），O(MAB)。"""
    if r == 0:
        return a.copy()
    p = np.pad(a, ((0, 0), (r, r), (r, r)))
    w = 2 * r + 1

    cs1 = np.zeros((p.shape[0], p.shape[1] + 1, p.shape[2]), dtype=np.int32)
    np.cumsum(p, axis=1, out=cs1[:, 1:])
    row = cs1[:, w:, :] - cs1[:, :-w, :]            # (M, A, B+2r)

    cs2 = np.zeros((row.shape[0], row.shape[1], row.shape[2] + 1), dtype=np.int32)
    np.cumsum(row, axis=2, out=cs2[:, :, 1:])
    return cs2[:, :, w:] - cs2[:, :, :-w]           # (M, A, B)


# --------------------------------------------------------------------------- 环形（仅对照）
@dataclass(frozen=True)
class Ring(Structure):
    """环形座位：每人看得见左右各 r 人。只用于"布局对照"那一个实验。"""

    N_: int
    r: int

    def __post_init__(self) -> None:
        if self.N_ < 2:
            raise ValueError("观众人数必须 >= 2")
        if not (0 <= self.r < self.N_):
            raise ValueError("可见半径要求 0 <= r < N")

    @property
    def shape(self) -> tuple[int]:
        return (self.N_,)

    @property
    def D(self) -> int:
        return int(min(2 * self.r, self.N_ - 1))

    def seed_indices(self, m0: int) -> list[int]:
        return list(range(min(max(int(m0), 0), self.N_)))

    def counts(self, s: np.ndarray) -> np.ndarray:
        """三倍拼接 + 前缀和，环形绕回，O(N)。"""
        N = self.N_
        si = np.asarray(s, dtype=np.int32)
        if 2 * self.r + 1 >= N:
            return si.sum(axis=1, keepdims=True) - si
        tri = np.concatenate([si, si, si], axis=1)
        cs = np.zeros((si.shape[0], 3 * N + 1), dtype=np.int32)
        np.cumsum(tri, axis=1, out=cs[:, 1:])
        lo = np.arange(N) + N - self.r
        hi = np.arange(N) + N + self.r + 1
        return cs[:, hi] - cs[:, lo] - si

    def label(self) -> str:
        return f"环形 N={self.N_}（r={self.r}）"


def ring(n: int, r: int) -> Ring:
    """构造一个环形座位（仅供布局对照实验使用）。"""
    return Ring(n, r)


def flat_index(st: Structure, positions) -> list[int]:
    """把座位坐标（Grid 的 (i,j) 或 Ring 的整数）压成展平下标。"""
    if isinstance(st, Grid):
        return [int(i) * st.ly + int(j) for i, j in positions]
    return [int(p) for p in positions]


def initial_state(st: Structure, m0: int, M: int, positions=None) -> np.ndarray:
    """第 0 轮：带头者鼓掌，其余人不拍。返回形状 (M, *st.shape) 的布尔数组。

    positions 给定时用它（例如"带头的人坐在角落"），否则用结构自带的默认位置
    （方形大厅是正中，环形是前 m0 个座位）。
    """
    s = np.zeros((M, *st.shape), dtype=bool)
    idx = flat_index(st, positions) if positions is not None else st.seed_indices(m0)
    if idx:
        s.reshape(M, -1)[:, idx] = True
    return s


@dataclass
class SimResult:
    """一次批量模拟的结果，所有数组长度都是 M（重复次数）。"""

    structure: Structure
    m0: int
    q: float
    seed: int
    final_size: np.ndarray      # S：终态鼓掌人数
    duration: np.ndarray        # 持续轮数（含最后一轮"无人新增"）
    first_round_new: np.ndarray  # 第 1 轮新增人数

    @property
    def M(self) -> int:
        return int(self.final_size.size)

    def thunder_rate(self, tau: float) -> float:
        """“掌声雷动”的经验频率：S >= tau * N。"""
        return float((self.final_size >= tau * self.structure.N).mean())

    def handful_rate(self, tau: float) -> float:
        """“寥寥几人”：有人接话，但没到雷动。"""
        S = self.final_size
        return float(((S > self.m0) & (S < tau * self.structure.N)).mean())

    def fizzle_rate(self) -> float:
        """“熄火”：最终只有带头者在拍。"""
        return float((self.final_size == self.m0).mean())

    def summary(self, tau: float = 0.5) -> dict:
        return {
            "structure": self.structure.label(),
            "m0": self.m0,
            "q": self.q,
            "M": self.M,
            "p_thunder": self.thunder_rate(tau),
            "p_handful": self.handful_rate(tau),
            "p_fizzle": self.fizzle_rate(),
            "median_S": float(np.median(self.final_size)),
            "mean_duration": float(self.duration.mean()),
        }


def simulate(
    structure: Structure,
    m0: int = 1,
    q: float = 0.02,
    M: int = 2000,
    seed: int = 20261201,
    max_rounds: int = 2000,
    batch: int = 1024,
    positions=None,
) -> SimResult:
    """模拟 M 次"带头鼓掌"，返回终态规模等统计量。

    positions 可以把带头者放到指定座位（默认是结构自带的位置：大厅正中）。
    """
    N = structure.N
    if not (0.0 < q <= 1.0):
        raise ValueError(f"传染力 q 必须在 (0,1] 内，收到 {q}")
    if M <= 0 or batch <= 0 or max_rounds <= 0:
        raise ValueError("M、batch、max_rounds 都必须为正")
    m0 = min(max(int(m0), 0), N)
    rng = np.random.default_rng(seed)

    final_size = np.empty(M, dtype=np.int32)
    duration = np.empty(M, dtype=np.int32)
    first_new = np.full(M, -1, dtype=np.int32)

    for start in range(0, M, batch):
        stop = min(start + batch, M)
        m = stop - start
        rng_b = np.random.default_rng(int(rng.integers(0, 2**63 - 1)))

        s = initial_state(structure, m0, m, positions)
        dur = np.empty(m, dtype=np.int32)
        first = np.full(m, -1, dtype=np.int32)
        idx = np.arange(m)
        t = 0
        while idx.size and t < max_rounds:
            sub = s[idx]
            c = structure.counts(sub)
            p = 1.0 - (1.0 - q) ** c
            new = (~sub) & (rng_b.random(sub.shape) < p)
            k = new.sum(axis=tuple(range(1, new.ndim)), dtype=np.int32)
            if t == 0:
                first[idx] = k
            s[idx] |= new
            keep = k > 0
            if not keep.all():
                dur[idx[~keep]] = t + 1
            idx = idx[keep]
            t += 1
        if idx.size:                      # 撞上 max_rounds（正常参数下不会发生）
            dur[idx] = max_rounds

        final_size[start:stop] = s.sum(axis=tuple(range(1, s.ndim)))
        duration[start:stop] = dur
        first_new[start:stop] = first

    return SimResult(
        structure=structure,
        m0=m0,
        q=q,
        seed=seed,
        final_size=final_size,
        duration=duration,
        first_round_new=first_new,
    )
