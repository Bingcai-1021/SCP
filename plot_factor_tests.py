"""读取统计结果，输出 PNG 和 PDF 图形。"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent / "factor_results"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
for font in ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei"):
    if any(item.name == font for item in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = font
        break
plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e5e9ef",
    "axes.unicode_minus": False, "pdf.fonttype": 42,
})
NAMES = {"upper": "上影线", "lower": "下影线", "size": "Size", "bp": "BP"}
COLORS = {"upper": "#23669a", "lower": "#bc581b"}
FACTORS = list(COLORS)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=300)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


ic = pd.read_csv(ROOT / "ic_daily.csv", parse_dates=["trade_date"]).set_index("trade_date")
groups = pd.read_csv(ROOT / "group_returns.csv", parse_dates=["trade_date"])
group_stats = pd.read_csv(ROOT / "group_summary.csv").query("sample == 'full'")
corr = pd.read_csv(ROOT / "correlation_summary.csv").query("sample == 'full'").set_index("factor")
reg = pd.read_csv(ROOT / "regression_summary.csv").query("sample == 'full'")

# 图 1、2：累计 Rank IC 和分年均值。
fig, ax = plt.subplots(figsize=(6.2, 2.65), layout="constrained")
for factor in FACTORS:
    ax.plot(ic.index, ic[factor].cumsum(), color=COLORS[factor], label=NAMES[factor])
ax.set(ylabel="Rank IC 累计值", xlabel="信号日")
ax.legend(frameon=False)
save(fig, "01_cumulative_ic")

annual = ic.groupby(ic.index.year)[FACTORS].mean()
fig, ax = plt.subplots(figsize=(6.2, 2.65), layout="constrained")
for off, factor in zip((-0.18, 0.18), FACTORS):
    ax.bar(annual.index + off, annual[factor], width=0.35,
           color=COLORS[factor], label=NAMES[factor])
ax.set(xticks=annual.index, ylabel="日度 Rank IC 均值", xlabel="信号年份")
ax.tick_params(axis="x", labelrotation=35)
ax.axhline(0, color="#47566a", linewidth=0.7)
ax.legend(frameon=False)
save(fig, "02_annual_ic")

# 图 3：十组年化收益。
fig, ax = plt.subplots(figsize=(6.2, 2.65), layout="constrained")
for off, factor in zip((-0.18, 0.18), FACTORS):
    g = group_stats[group_stats.factor == factor].set_index("group")
    ax.bar(np.arange(1, 11) + off, g.loc[[f"g{i}" for i in range(1, 11)], "annual_return"],
           width=0.34, color=COLORS[factor], label=NAMES[factor])
ax.set(xticks=range(1, 11), xticklabels=[f"G{i}" for i in range(1, 11)],
       ylabel="组内收益年化值", xlabel="因子频率从低到高")
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.axhline(0, color="#47566a", linewidth=0.7)
ax.legend(frameon=False)
save(fig, "03_decile_returns")

# 图 4：两端分组差，每六个观察期取滚动平均。
fig, ax = plt.subplots(figsize=(6.2, 2.65), layout="constrained")
for factor in FACTORS:
    g = groups[groups.factor == factor].set_index("trade_date")
    ax.plot(g.index, g.spread.rolling(6).mean(), color=COLORS[factor], label=NAMES[factor])
ax.set(ylabel="G1 − G10", xlabel="信号日")
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.axhline(0, color="#47566a", linewidth=0.7)
ax.legend(frameon=False)
save(fig, "04_spread")

# 图 5：日度截面 Pearson 相关系数的时间均值。
fig, ax = plt.subplots(figsize=(6.2, 2.65), layout="constrained")
labels = list(NAMES)
m = corr.loc[labels, labels].to_numpy()
im = ax.imshow(m, cmap="RdBu_r", vmin=-1, vmax=1)
fig.colorbar(im, ax=ax, ticks=[-1, -0.5, 0, 0.5, 1], shrink=0.88, pad=0.03)
for (row, col), value in np.ndenumerate(m):
    ax.text(col, row, f"{value:.2f}", ha="center", va="center",
            color="white" if abs(value) > 0.60 else "#182235")
ax.set(xticks=range(4), yticks=range(4), xticklabels=NAMES.values(), yticklabels=NAMES.values())
ax.grid(False)
save(fig, "05_correlation")

# 图 6：影线的回归系数及 Newey–West 95% 置信区间。
fig, ax = plt.subplots(figsize=(6.2, 2.65), layout="constrained")
labels = ["单独加入上影线", "单独加入下影线", "同时加入：上影线", "同时加入：下影线"]
terms = [("base_upper", "upper"), ("base_lower", "lower"),
         ("base_both", "upper"), ("base_both", "lower")]
for i, (model, term) in enumerate(terms):
    row = reg[(reg.model == model) & (reg.term == term)].iloc[0]
    ax.errorbar(row.mean_beta, i, xerr=[[row.mean_beta - row.ci_low],
                                       [row.ci_high - row.mean_beta]], fmt="o",
                color=COLORS[term], capsize=3)
ax.set(yticks=range(4), yticklabels=labels, xlabel="平均回归系数（20 日收益变化）")
ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=2))
ax.axvline(0, color="#47566a", linewidth=0.7)
ax.invert_yaxis()
save(fig, "06_regression")
