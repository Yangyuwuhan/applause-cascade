"""数值实验：相图、结局构成、解析对照、边界稳健性、双带头者、布局对照。

所有随机性都由 derive_seed(seed, ...) 派生，固定种子即可数值逐项复现
（docs/results/key_numbers.json 里只有生成时间会变）。
"""

from __future__ import annotations

import csv
import json
import math
import platform
import zlib
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .model import Grid, ring, simulate
from .theory import (
    critical_r_closed,
    critical_r_hall,
    critical_r_scan,
    dbar_real,
    initial_increment,
    p_fizzle,
    visible_pairs,
    wilson_ci,
)

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "docs" / "results"



# --------------------------------------------------------------------------- 参数
@dataclass(frozen=True)
class Params:
    """一次运行的全部参数。改命令行参数即可，不需要配置文件。"""

    lx: int = 31              # 大厅横向座位数
    ly: int = 21              # 大厅纵向座位数（31×21 = 651 座）
    m0: int = 1               # 带头人数（1 或 2）
    tau: float = 0.5          # “掌声雷动”的定义：S >= tau * N
    q_line: float = 0.02      # 结局构成与对照表用的传染力
    rs: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 8, 10)      # 可见半径扫描
    qs: tuple[float, ...] = (0.01, 0.02, 0.03, 0.05, 0.08, 0.12)  # 传染力扫描
    m_phase: int = 2000       # 相图每格模拟次数
    m_comp: int = 4000        # 结局构成每点模拟次数
    m_table: int = 50000      # 对照表每项模拟次数（4 个子种子合并）
    m_leader: int = 4000      # 双带头者对照
    m_robust: int = 4000      # 边界稳健性
    m_layout: int = 2000      # 布局对照
    seed: int = 20261201
    # 稳健性实验用到的其它大厅（只看尺寸，不参与主结果）
    robust_halls: tuple[tuple[int, int], ...] = ((21, 15), (31, 21), (51, 33))
    robust_rs: tuple[int, ...] = (2, 3, 4, 5)
    ring_rs: tuple[int, ...] = (4, 12, 24, 40)   # 环形对照：N=200 座
    grid_rs: tuple[int, ...] = (1, 2, 3, 4)      # 与上面的可见人数一一对应

    @property
    def N(self) -> int:
        return self.lx * self.ly

    def grid(self, r: int, lx: int | None = None, ly: int | None = None) -> Grid:
        return Grid(lx or self.lx, ly or self.ly, r)

    def label(self) -> str:
        return f"{self.lx}×{self.ly}={self.N} 座，m0={self.m0}，tau={self.tau:g}"


def make_params(**kw) -> Params:
    """从命令行参数构造 Params：支持 rs/qs 传列表，自动校验必含的半径。"""
    known = {f for f in Params.__dataclass_fields__}
    clean = {}
    for k, v in kw.items():
        if v is None or k not in known:
            continue
        if k == "rs":
            v = tuple(int(x) for x in v)
        elif k == "qs":
            v = tuple(float(x) for x in v)
        elif k in ("lx", "ly", "m0", "m_phase", "m_comp", "m_table", "m_leader",
                   "m_robust", "m_layout", "seed"):
            v = int(v)
        elif k in ("tau", "q_line"):
            v = float(v)
        clean[k] = v
    cfg = Params(**clean)
    if not (0.0 < cfg.q_line < 1.0):
        raise SystemExit(f"传染力 q 必须在 (0,1) 内，收到 {cfg.q_line}")
    cfg = replace(cfg, qs=tuple(sorted({*cfg.qs, cfg.q_line})))
    need = {1, 2, 3, 4, 8}
    miss = sorted(need - set(cfg.rs))
    if miss:
        raise SystemExit(
            "rs 必须包含 %s（对照表用 1–4，结局构成用到 8），缺少 %s。例如：--rs 1 2 3 4 5 6 8 10"
            % (sorted(need), miss)
        )
    return cfg

def derive_seed(base: int, *tags) -> int:
    """由 base 与标签派生稳定的子种子（不依赖 Python 的随机哈希）。"""
    tag = "|".join(str(t) for t in tags)
    return int(np.random.SeedSequence([base, zlib.crc32(tag.encode())]).generate_state(1)[0])


def _half(k: int, M: int) -> float:
    lo, hi = wilson_ci(k, M)
    return 0.5 * (hi - lo)


def _interp_crossing(xs, ys, level: float = 0.5) -> float | None:
    for i in range(len(ys) - 1):
        y0, y1 = ys[i], ys[i + 1]
        if (y0 - level) * (y1 - level) <= 0 and y1 != y0:
            return float(xs[i] + (level - y0) * (xs[i + 1] - xs[i]) / (y1 - y0))
    return None


# --------------------------------------------------------------------------- E1
def phase_diagram(cfg: Params) -> dict:
    """E1：q × r 的雷动概率相图。"""
    p = np.zeros((len(cfg.rs), len(cfg.qs)))
    pf = np.zeros_like(p)
    med = np.zeros_like(p)
    half = np.zeros_like(p)
    for i, r in enumerate(cfg.rs):
        g = cfg.grid(r)
        for j, q in enumerate(cfg.qs):
            res = simulate(g, m0=cfg.m0, q=q, M=cfg.m_phase,
                           seed=derive_seed(cfg.seed, "phase", r, q))
            k = int((res.final_size >= cfg.tau * g.N).sum())
            p[i, j] = k / cfg.m_phase
            half[i, j] = _half(k, cfg.m_phase)
            pf[i, j] = float((res.final_size == cfg.m0).mean())
            med[i, j] = float(np.median(res.final_size))
    return {"q": list(cfg.qs), "r": list(cfg.rs), "p_thunder": p.tolist(),
            "thunder_half": half.tolist(), "p_fizzle": pf.tolist(),
            "median_S": med.tolist(), "M": cfg.m_phase, "N": cfg.N,
            "m0": cfg.m0, "tau": cfg.tau}


# --------------------------------------------------------------------------- E2
def composition(cfg: Params) -> dict:
    """E2：固定 q，三种结局（熄火 / 寥寥几人 / 雷动）占比随 r 的变化。"""
    p_f, p_h, p_t, half = [], [], [], []
    dur_t, dur_f = [], []
    for r in cfg.rs:
        g = cfg.grid(r)
        res = simulate(g, m0=cfg.m0, q=cfg.q_line, M=cfg.m_comp,
                       seed=derive_seed(cfg.seed, "composition", r))
        S = res.final_size
        th = S >= cfg.tau * g.N
        k = int(th.sum())
        p_f.append(float((S == cfg.m0).mean()))
        p_h.append(float(((S > cfg.m0) & ~th).mean()))
        p_t.append(k / cfg.m_comp)
        half.append(_half(k, cfg.m_comp))
        dur_t.append(float(res.duration[th].mean()) if th.any() else float("nan"))
        dur_f.append(float(res.duration[~th].mean()) if (~th).any() else float("nan"))
    return {"q": cfg.q_line, "r": list(cfg.rs), "p_fizzle": p_f,
            "p_handful": p_h, "p_thunder": p_t, "thunder_half": half,
            "duration_thunder": dur_t, "duration_fizzle": dur_f,
            "M": cfg.m_comp, "N": cfg.N, "tau": cfg.tau}


# --------------------------------------------------------------------------- E3
def theory_vs_sim(cfg: Params, pool: int = 4) -> list[dict]:
    """E3：解析式与模拟逐项对照（对照表的来源）。

    每行用 pool 个互相独立的子种子各跑 M/pool 次再合并统计：
    这样单一种子的偶然偏移会被平均掉，区间也更稳（复跑可见 r=4 那行回到理论值附近）。
    """
    rows: list[dict] = []
    per = max(1, cfg.m_table // pool)
    M = per * pool

    def _run(st, tag: str, m0: int):
        fizzle = 0
        firsts = []
        for j in range(pool):
            res = simulate(st, m0=m0, q=cfg.q_line, M=per,
                           seed=derive_seed(cfg.seed, tag, j))
            fizzle += int((res.final_size == m0).sum())
            firsts.append(res.first_round_new)
        return fizzle, np.concatenate(firsts)

    for r in (1, 2, 3, 4):
        g = cfg.grid(r)
        theory = p_fizzle(g, cfg.m0, cfg.q_line)
        k, _ = _run(g, f"tvs-fizzle-{r}", cfg.m0)
        lo, hi = wilson_ci(k, M)
        rows.append({
            "label": f"熄火 r={r}", "kind": "prob",
            "theory": float(theory), "sim": k / M, "M": M,
            "ci_lo": lo, "ci_hi": hi,
            "rel_err": abs(k / M - theory) / theory,
            "D": g.D, "dbar": g.dbar, "r": r, "q": cfg.q_line,
        })
    # 第一轮期望新增：E[新增] = m0·D·q
    r = 4
    g = cfg.grid(r)
    theory = initial_increment(g, cfg.m0, cfg.q_line)
    _, x_all = _run(g, "tvs-inc", cfg.m0)
    x = x_all.astype(float)
    se = x.std(ddof=1) / math.sqrt(x.size)
    rows.append({
        "label": f"首轮新增 r={r}", "kind": "mean",
        "theory": float(theory), "sim": float(x.mean()), "M": M,
        "ci_lo": float(x.mean() - 1.959963984540054 * se),
        "ci_hi": float(x.mean() + 1.959963984540054 * se),
        "rel_err": abs(x.mean() - theory) / theory,
        "D": g.D, "dbar": g.dbar, "r": r, "q": cfg.q_line,
    })
    return rows


# --------------------------------------------------------------------------- E4
def hall_robustness(cfg: Params) -> dict:
    """E4：三个大小不同的报告厅——边界到底影响多少？

    同一 (r, q) 下比较三种规模，看边界是不是结论的主因。
    """
    rows = []
    for (lx, ly) in cfg.robust_halls:
        thunder = []
        fizzle = []
        for r in cfg.robust_rs:
            gg = Grid(lx, ly, r)
            res = simulate(gg, m0=cfg.m0, q=cfg.q_line, M=cfg.m_robust,
                           seed=derive_seed(cfg.seed, "robust", lx, ly, r))
            k = int((res.final_size >= cfg.tau * gg.N).sum())
            thunder.append(k / cfg.m_robust)
            fizzle.append(float((res.final_size == cfg.m0).mean()))
        cross = _interp_crossing(list(cfg.robust_rs), thunder)
        rows.append({
            "lx": lx, "ly": ly, "N": lx * ly,
            "dbar_r3": dbar_real(3.0, lx, ly),
            "r_star_hall": critical_r_hall(cfg.q_line, lx, ly, cfg.m0),
            "r_cross_sim": cross,
            "thunder": thunder,
            "fizzle": fizzle,
            "rs": list(cfg.robust_rs),
            "dbar4": [dbar_real(float(r), lx, ly) for r in cfg.robust_rs],
            "M": cfg.m_robust,
        })
    gap_th = max(max(row["thunder"][j] for row in rows) - min(row["thunder"][j] for row in rows)
                 for j in range(len(cfg.robust_rs)))
    gap_fz = max(max(row["fizzle"][j] for row in rows) - min(row["fizzle"][j] for row in rows)
                 for j in range(len(cfg.robust_rs)))
    return {"rows": rows, "q": cfg.q_line, "m0": cfg.m0, "tau": cfg.tau,
            "r_flat_closed": critical_r_closed(cfg.q_line, cfg.m0),
            "max_gap_thunder": gap_th, "max_gap_fizzle": gap_fz}


# --------------------------------------------------------------------------- E5
def leader_check(cfg: Params) -> dict:
    """E5：r=3 时 1 人 vs 2 人带头（两人相距 2r+1 座，可视区不重叠）。"""
    r = 3
    g = cfg.grid(r)
    rows = []
    for m0 in (1, 2):
        res = simulate(g, m0=m0, q=cfg.q_line, M=cfg.m_leader,
                       seed=derive_seed(cfg.seed, "leader", m0))
        k = int((res.final_size >= cfg.tau * g.N).sum())
        lo, hi = wilson_ci(k, cfg.m_leader)
        rows.append({"m0": m0, "p": k / cfg.m_leader, "ci_lo": lo, "ci_hi": hi,
                     "M": cfg.m_leader})
    return {"r": r, "q": cfg.q_line, "rows": rows,
            "r_star_closed": {m: critical_r_closed(cfg.q_line, m) for m in (1, 2)},
            "W": {m: visible_pairs(g, m) for m in (1, 2)}}


# --------------------------------------------------------------------------- E6
def corner_check(cfg: Params) -> dict:
    """E4b：同一个人、同一个 r，只把带头的座位从正中挪到角落。

    这是"边界确实存在、而且公式能精确处理它"的直接证据：
    角落能看见的人少，于是 (1-q)^W 里的 W 变小，熄火概率升高。
    """
    r = 3
    g = cfg.grid(r)
    out = {"r": r, "q": cfg.q_line, "M": cfg.m_leader}
    for name, pos in (("center", g.leaders(1)), ("corner", [(0, 0)])):
        w = visible_pairs(g, 1, positions=pos)
        theory = p_fizzle(g, 1, cfg.q_line, positions=pos)
        res = simulate(g, m0=1, q=cfg.q_line, M=cfg.m_leader,
                       seed=derive_seed(cfg.seed, "corner", name),
                       positions=pos)
        k = int((res.final_size == 1).sum())
        lo, hi = wilson_ci(k, cfg.m_leader)
        out[name] = {"W": w, "theory": theory, "sim": k / cfg.m_leader,
                     "ci_lo": lo, "ci_hi": hi,
                     "thunder": float((res.final_size >= cfg.tau * g.N).mean())}
    return out


# --------------------------------------------------------------------------- E6
def layout_check(cfg: Params) -> dict:
    """E6：环形与方形在"可见人数 D 相同"下的对照——布局只是刻度变换。"""
    if len(cfg.ring_rs) != len(cfg.grid_rs):
        raise ValueError("ring_rs 与 grid_rs 必须等长（逐个配对比较相同可见人数）")
    rows = []
    for rr, gr in zip(cfg.ring_rs, cfg.grid_rs):
        ring_st = ring(200, rr)
        grid_st = cfg.grid(gr)
        out = {"D": 2 * rr, "ring_r": rr, "grid_r": gr}
        for name, st in (("ring", ring_st), ("grid", grid_st)):
            res = simulate(st, m0=cfg.m0, q=cfg.q_line, M=cfg.m_layout,
                           seed=derive_seed(cfg.seed, "layout", name, rr))
            out[f"{name}_thunder"] = float((res.final_size >= cfg.tau * st.N).mean())
            out[f"{name}_fizzle"] = float((res.final_size == cfg.m0).mean())
            out[f"{name}_N"] = st.N
        assert out["D"] == min(2 * rr, 199) == (2 * gr + 1) ** 2 - 1, "可见人数没对齐"
        rows.append(out)
    return {"rows": rows, "q": cfg.q_line, "M": cfg.m_layout}


# --------------------------------------------------------------------------- 汇总
def build_all(cfg: Params | None = None, verbose: bool = True) -> dict:
    cfg = cfg or Params()
    results = {}
    for name, fn in (
        ("phase", phase_diagram),
        ("composition", composition),
        ("table1", theory_vs_sim),
        ("robust", hall_robustness),
        ("leader_check", leader_check),
        ("corner", corner_check),
        ("layout", layout_check),
    ):
        if verbose:
            print(f"  · 运行实验 {name} ...", flush=True)
        results[name] = fn(cfg)

    phase, comp, robust = results["phase"], results["composition"], results["robust"]
    # 对照表追加一行：角落带头的熄火概率——同一个人、同一个 r，只换座位
    cn = results["corner"]
    results["table1"].append({
        "label": f"熄火（角落带头）r={cn['r']}",
        "kind": "prob",
        "theory": cn["corner"]["theory"], "sim": cn["corner"]["sim"], "M": cn["M"],
        "ci_lo": cn["corner"]["ci_lo"], "ci_hi": cn["corner"]["ci_hi"],
        "rel_err": abs(cn["corner"]["sim"] - cn["corner"]["theory"]) / cn["corner"]["theory"],
        "D": cn["corner"]["W"], "dbar": cfg.grid(cn["r"]).dbar,
        "r": cn["r"], "q": cfg.q_line,
    })
    qi = phase["q"].index(cfg.q_line) if cfg.q_line in phase["q"] else 0
    cross = _interp_crossing(phase["r"], [phase["p_thunder"][i][qi] for i in range(len(phase["r"]))])
    comp_r = comp["r"]
    r_ref = min(comp_r, key=lambda x: abs(x - 3))
    i_ref = comp_r.index(r_ref)
    i_peak = int(np.argmax(comp["p_handful"]))
    r_last = 8 if 8 in comp_r else comp_r[-1]
    i_last = comp_r.index(r_last)
    leader = {row["m0"]: row for row in results["leader_check"]["rows"]}
    prob_rows = [r for r in results["table1"] if r["kind"] == "prob"]
    corner = results["corner"]

    headline = {
        "N": cfg.N, "lx": cfg.lx, "ly": cfg.ly, "m0": cfg.m0, "tau": cfg.tau,
        "q_line": cfg.q_line,
        "r_ref": r_ref,
        "d_r_ref": cfg.grid(r_ref).D,
        "d_r1": cfg.grid(1).D, "d_r2": cfg.grid(2).D,
        "d_r3": cfg.grid(3).D, "d_r4": cfg.grid(4).D,
        "dbar_r_ref": cfg.grid(r_ref).dbar,
        "p_fizzle_r1": p_fizzle(cfg.grid(1), cfg.m0, cfg.q_line),
        "p_fizzle_r2": p_fizzle(cfg.grid(2), cfg.m0, cfg.q_line),
        "p_fizzle_r3": p_fizzle(cfg.grid(3), cfg.m0, cfg.q_line),
        "p_fizzle_r4": p_fizzle(cfg.grid(4), cfg.m0, cfg.q_line),
        "visible_pairs_r2": visible_pairs(cfg.grid(2), cfg.m0),
        "visible_pairs_r4": visible_pairs(cfg.grid(4), cfg.m0),
        "critical_r_closed_q002": critical_r_closed(0.02, cfg.m0),
        "critical_r_closed_q005": critical_r_closed(0.05, cfg.m0),
        "critical_r_closed_m0_2": critical_r_closed(cfg.q_line, 2),
        "critical_r_scan_q002": critical_r_scan(0.02, cfg.m0),
        "critical_r_hall_q002": critical_r_hall(cfg.q_line, cfg.lx, cfg.ly, cfg.m0),
        "r_cross_q002": cross,
        "thunder_r_ref": comp["p_thunder"][i_ref],
        "thunder_r_ref_half": comp["thunder_half"][i_ref],
        "comp_peak": {"r": comp_r[i_peak], "p_fizzle": comp["p_fizzle"][i_peak],
                      "p_handful": comp["p_handful"][i_peak],
                      "p_thunder": comp["p_thunder"][i_peak]},
        "comp_last": {"r": comp_r[i_last], "p_fizzle": comp["p_fizzle"][i_last],
                      "p_thunder": comp["p_thunder"][i_last]},
        "duration_thunder": comp["duration_thunder"][i_ref],
        "duration_fizzle": comp["duration_fizzle"][i_ref],
        "leader": {"r": results["leader_check"]["r"],
                   "m0_1": leader[1]["p"], "m0_2": leader[2]["p"],
                   "ci_1": [leader[1]["ci_lo"], leader[1]["ci_hi"]],
                   "ci_2": [leader[2]["ci_lo"], leader[2]["ci_hi"]],
                   "r_star_1": results["leader_check"]["r_star_closed"][1],
                   "r_star_2": results["leader_check"]["r_star_closed"][2]},
        "robust_cross": [{"hall": [row["lx"], row["ly"]], "N": row["N"],
                          "r_star_hall": row["r_star_hall"],
                          "r_cross_sim": row["r_cross_sim"]} for row in robust["rows"]],
        "robust_max_gap": robust["max_gap_thunder"],
        "robust_fizzle_gap": robust["max_gap_fizzle"],
        "robust_smallest": {"N": robust["rows"][0]["N"],
                            "thunder_r2": robust["rows"][0]["thunder"][0]},
        "robust_largest": {"N": robust["rows"][-1]["N"],
                           "thunder_r2": robust["rows"][-1]["thunder"][0]},
        "layout_min_gap": min(abs(row["ring_thunder"] - row["grid_thunder"])
                              for row in results["layout"]["rows"]),
        "layout_max_gap": max(abs(row["ring_thunder"] - row["grid_thunder"])
                              for row in results["layout"]["rows"]),
        "corner": {"r": corner["r"],
                   "W_center": corner["center"]["W"],
                   "W_corner": corner["corner"]["W"],
                   "fizzle_center_theory": corner["center"]["theory"],
                   "fizzle_center_sim": corner["center"]["sim"],
                   "fizzle_corner_theory": corner["corner"]["theory"],
                   "fizzle_corner_sim": corner["corner"]["sim"],
                   "thunder_center": corner["center"]["thunder"],
                   "thunder_corner": corner["corner"]["thunder"]},
    }

    out = {
        "meta": {
            "seed": cfg.seed,
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "fast_mode": False,
            "model": "方形大厅 Lx×Ly，方形视野半径 r，真实边界；无自发率",
            "params": cfg.label(),
            "note": "所有数字均由本文件计算产生。",
        },
        "params": {"lx": cfg.lx, "ly": cfg.ly, "N": cfg.N, "m0": cfg.m0,
                   "tau": cfg.tau, "q_line": cfg.q_line, "seed": cfg.seed},
        "headline": headline,
        **results,
    }

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "key_numbers.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    _write_phase_csv(RESULTS / "phase.csv", phase)
    _write_composition_csv(RESULTS / "composition.csv", comp)
    _write_rows_csv(RESULTS / "table1.csv", results["table1"])
    _write_robust_csv(RESULTS / "robust.csv", robust, cfg)
    _write_layout_csv(RESULTS / "layout.csv", results["layout"])
    if verbose:
        print(f"  · 已写出 {RESULTS / 'key_numbers.json'}")
    return out


def _write_phase_csv(path: Path, phase: dict) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["r"] + [f"q={q}" for q in phase["q"]])
        for i, r in enumerate(phase["r"]):
            w.writerow([r] + [f"{v:.4f}" for v in phase["p_thunder"][i]])


def _write_composition_csv(path: Path, comp: dict) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["r", "p_fizzle", "p_handful", "p_thunder", "thunder_half"])
        for i, r in enumerate(comp["r"]):
            w.writerow([r, f"{comp['p_fizzle'][i]:.4f}", f"{comp['p_handful'][i]:.4f}",
                        f"{comp['p_thunder'][i]:.4f}", f"{comp['thunder_half'][i]:.4f}"])


def _write_rows_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for row in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})


def _write_robust_csv(path: Path, robust: dict, cfg: Config) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["hall", "N", "r", "dbar", "thunder"])
        for row in robust["rows"]:
            for j, r in enumerate(row["rs"]):
                w.writerow([f"{row['lx']}x{row['ly']}", row["N"], r,
                            f"{row['dbar4'][j]:.4f}", f"{row['thunder'][j]:.4f}"])


def _write_layout_csv(path: Path, layout: dict) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(layout["rows"][0].keys()))
        w.writeheader()
        for row in layout["rows"]:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in row.items()})
