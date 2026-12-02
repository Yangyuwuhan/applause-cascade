#!/usr/bin/env python
"""掌声级联：输入参数，输出统计数据与图像。

只依赖 Python + numpy + matplotlib，Windows / macOS / Linux 通用。

用法（在项目根目录执行）：
    python run.py                          # 默认：31×21=651 座、q=0.02、1 人带头
    python run.py --lx 41 --ly 27 --q 0.03 # 换大厅与传染力
    python run.py --fast                   # 抽样量缩到 1/10，几十秒出结果
    python run.py --help                   # 看全部参数

输出：
    docs/results/key_numbers.json   全部统计量（唯一数据源）
    docs/results/*.csv              相图、结局构成、对照表、稳健性、布局对照
    docs/figures/*.png              相图与结局构成、大厅示意、双带头者、终态分布
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

# matplotlib 的字体缓存目录：放在项目内，避免个别机器上 ~/.cache 不可写
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplcache"))
os.environ.setdefault("MPLBACKEND", "Agg")


def _ensure_path() -> None:
    src = str(ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)


def _utf8_stdout() -> None:
    """Windows 控制台默认 GBK，打印中文可能乱码；能改就改成 UTF-8。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def parse_args(argv=None) -> argparse.Namespace:
    from applause.experiments import Params

    d = Params()
    ap = argparse.ArgumentParser(
        description="掌声级联：输入参数，输出统计数据与图像",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--lx", type=int, default=d.lx, help="大厅横向座位数")
    ap.add_argument("--ly", type=int, default=d.ly, help="大厅纵向座位数")
    ap.add_argument("--m0", type=int, default=d.m0, help="带头人数（1 或 2）")
    ap.add_argument("--q", type=float, dest="q_line", default=d.q_line,
                    help="传染力 q（结局构成与对照表用）")
    ap.add_argument("--tau", type=float, default=d.tau,
                    help="“雷动”的定义：终态人数 >= tau*N")
    ap.add_argument("--seed", type=int, default=d.seed, help="随机种子")
    ap.add_argument("--rs", type=int, nargs="+", default=list(d.rs),
                    help="可见半径扫描（须含 1 2 3 4 8）")
    ap.add_argument("--qs", type=float, nargs="+", default=list(d.qs),
                    help="传染力扫描（--q 会自动并入）")
    ap.add_argument("--fast", action="store_true", help="抽样量缩到 1/10，调参用")
    ap.add_argument("--no-plots", action="store_true", help="只算统计量，不出图")
    ap.add_argument("--dpi", type=int, default=200, help="图片分辨率")
    return ap.parse_args(argv)


def _fast(cfg):
    """--fast：所有样本量缩到 1/10（下限 200）。"""
    from dataclasses import replace

    s = lambda x: max(200, int(x * 0.1))
    return replace(cfg, m_phase=s(cfg.m_phase), m_comp=s(cfg.m_comp),
                   m_table=s(cfg.m_table), m_leader=s(cfg.m_leader),
                   m_robust=s(cfg.m_robust), m_layout=s(cfg.m_layout))


def _row(cells, widths) -> str:
    return "".join(str(c).ljust(w) if i == 0 else str(c).rjust(w)
                   for i, (c, w) in enumerate(zip(cells, widths)))


def print_summary(kn: dict, cfg) -> None:
    """把关键统计量打印成几张看得懂的小表。"""
    h, comp = kn["headline"], kn["composition"]
    line = "-" * 68

    print("\n" + "=" * 68)
    print("运行参数")
    print("=" * 68)
    print(f"  大厅 {cfg.lx}×{cfg.ly} = {cfg.N} 座 | 带头 {cfg.m0} 人 | q = {cfg.q_line:g}"
          f" | tau = {cfg.tau:g} | 种子 {cfg.seed}")
    print(f"  可见半径 r = {list(cfg.rs)}，对应内圈可见人数 D = "
          f"{[cfg.grid(r).D for r in cfg.rs]}")

    print("\n" + "=" * 68)
    print("三条公式（解析值）")
    print("=" * 68)
    print(f"  g(c) = 1-(1-q)^c ； P(S=m0) = (1-q)^W，正中带头 W = m0·D")
    print(f"  熄火概率 r=1,2,3,4： " + "  ".join(
        f"{h[f'p_fizzle_r{r}']:.4f}" for r in (1, 2, 3, 4)))
    print(f"  点火门槛 m0·D·q >= 1 ： r*(无穷大厅) = {h['critical_r_closed_q002']:.2f}"
          f" | 整数最小 r = {h['critical_r_scan_q002']}"
          f" | 本大厅一阶估计 = {h['critical_r_hall_q002']:.2f}")
    print(f"  模拟的 50% 临界 = {h['r_cross_q002']:.2f}"
          f"（q={cfg.q_line:g}，r={h['r_ref']} 时雷动概率 "
          f"{h['thunder_r_ref']:.3f} ± {h['thunder_r_ref_half']:.3f}）")

    print("\n" + "=" * 68)
    print(f"三种结局的占比（q = {cfg.q_line:g}，每点 {comp['M']} 次模拟）")
    print("=" * 68)
    print(_row(["  r", "熄火", "寥寥几人", "雷动"], [6, 10, 12, 10]))
    for i, r in enumerate(comp["r"]):
        print(_row([f"  {r}", f"{comp['p_fizzle'][i]:.3f}", f"{comp['p_handful'][i]:.3f}",
                    f"{comp['p_thunder'][i]:.3f}"], [6, 10, 12, 10]))

    print("\n" + "=" * 68)
    print(f"解析 vs 模拟（每项 {kn['table1'][0]['M']} 次，Wilson 95% 区间）")
    print("=" * 68)
    print(_row(["  项目", "理论值", "模拟值", "95% 区间", "误差"], [22, 9, 9, 22, 8]))
    for row in kn["table1"]:
        print(_row([f"  {row['label']}", f"{row['theory']:.4f}", f"{row['sim']:.4f}",
                    f"{row['ci_lo']:.4f}-{row['ci_hi']:.4f}",
                    f"{100 * row['rel_err']:.2f}%"], [22, 9, 9, 22, 8]))

    print("\n" + "=" * 68)
    print("其他对照")
    print("=" * 68)
    small, large = h["robust_cross"][0]["N"], h["robust_cross"][-1]["N"]
    print(f"  边界：大厅从 {small} 座到 {large} 座，"
          f"同 (r,q) 下雷动概率最大差 {100 * h['robust_max_gap']:.1f} 个百分点")
    print(f"  角落带头：W 从 {h['corner']['W_center']} 变 {h['corner']['W_corner']}，"
          f"熄火 {h['corner']['fizzle_center_theory']:.3f} → "
          f"{h['corner']['fizzle_corner_theory']:.3f}（模拟 "
          f"{h['corner']['fizzle_corner_sim']:.3f}）")
    print(f"  布局对照：同可见人数下，环形与方形的雷动概率最大差 "
          f"{100 * h['layout_max_gap']:.1f} 个百分点")
    print(f"  双带头者（r={h['leader']['r']}）：雷动 {h['leader']['m0_1']:.3f} → "
          f"{h['leader']['m0_2']:.3f}")
    print(line)


def main(argv=None) -> int:
    _ensure_path()
    _utf8_stdout()
    args = parse_args(argv)
    t0 = time.time()

    from applause.experiments import build_all, make_params

    cfg = make_params(
        lx=args.lx, ly=args.ly, m0=args.m0, q_line=args.q_line, tau=args.tau,
        seed=args.seed, rs=args.rs, qs=args.qs,
    )
    if args.fast:
        cfg = _fast(cfg)

    print("=" * 68)
    print("掌声级联：开始运行")
    print("=" * 68)
    kn = build_all(cfg)

    if not args.no_plots:
        from applause.plots import figure_all

        print("\n生成图像 ...", flush=True)
        pngs = figure_all(kn, cfg, out_dir=ROOT / "docs" / "figures", dpi=args.dpi)
        for p in pngs:
            print(f"  · {Path(p).relative_to(ROOT)}")

    print_summary(kn, cfg)
    print("\n输出文件：")
    print(f"  {Path('docs/results/key_numbers.json')}  （全部统计量的唯一数据源）")
    for name in ("phase.csv", "composition.csv", "table1.csv", "robust.csv", "layout.csv"):
        print(f"  docs/results/{name}")
    if not args.no_plots:
        print("  docs/figures/*.png")
    print(f"\n完成，用时 {time.time() - t0:.1f} 秒。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
