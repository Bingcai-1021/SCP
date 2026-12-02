from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# -----------------------------------------------------------------------------
# User settings
# -----------------------------------------------------------------------------
DATA_PATH = Path(
    r"D:\Users\Administrator\Desktop\案例实务分析大作月\backtest_data.parquet"
)

# Change this path if desired. By default, outputs go to a child folder beside
# this Python file. Spyder's current working directory does not affect the path.
DEFAULT_OUTPUT_DIR = Path(r"D:\Users\Administrator\Desktop\backtest_outputs")
OUTPUT_DIR = DEFAULT_OUTPUT_DIR
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)



TOP_FRACTION = 0.20
ANNUAL_WEEKS = 52
RISK_FREE_RATE = 0.0

# Columns needed by the backtest.
USECOLS = [
    "stock_code",
    "trade_date",
    "adjusted_close",
    "csi300_close",
    "is_week_end",
    "eligible",
    "size",
    "bp",
    "weighted_upper_shadow",
    "weighted_lower_shadow",
]

FACTOR_COLS = [
    "size",
    "bp",
    "weighted_upper_shadow",
    "weighted_lower_shadow",
]


# -----------------------------------------------------------------------------
# Data preparation
# -----------------------------------------------------------------------------
def load_data(path: Path) -> pd.DataFrame:
    """Load only the columns required by the weekly backtest."""
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    df = pq.read_table(path, columns=USECOLS).to_pandas()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df["stock_code"] = df["stock_code"].astype(str).str.zfill(6)
    return df


def build_weekly_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Build the eligible week-end cross-section used to form signals."""
    panel = df.loc[
        df["is_week_end"] & df["eligible"],
        ["stock_code", "trade_date", *FACTOR_COLS],
    ].copy()

    panel = panel.dropna(subset=FACTOR_COLS)
    panel = panel.drop_duplicates(["trade_date", "stock_code"], keep="last")
    panel = panel.sort_values(["trade_date", "stock_code"]).reset_index(drop=True)

    if panel.empty:
        raise ValueError("No eligible week-end observations were found.")

    return panel


def _pct_rank(series: pd.Series) -> pd.Series:
    """Map ascending ranks to [0, 1], with average ranks for ties."""
    n_valid = int(series.notna().sum())
    if n_valid <= 1:
        return pd.Series(np.nan, index=series.index, dtype=float)
    return (series.rank(method="average") - 1.0) / (n_valid - 1.0)


def add_factor_scores(panel: pd.DataFrame) -> pd.DataFrame:
    """Construct the benchmark and research model scores."""
    panel = panel.copy()

    # Small size, low shadow frequency, and high BP receive higher scores.
    panel["size_score"] = panel.groupby("trade_date")["size"].transform(_pct_rank)
    panel["bp_score"] = panel.groupby("trade_date")["bp"].transform(_pct_rank)
    panel["upper_score"] = panel.groupby("trade_date")[
        "weighted_upper_shadow"
    ].transform(_pct_rank)
    panel["lower_score"] = panel.groupby("trade_date")[
        "weighted_lower_shadow"
    ].transform(_pct_rank)

    panel["size_score"] = 1.0 - panel["size_score"]
    panel["upper_score"] = 1.0 - panel["upper_score"]
    panel["lower_score"] = 1.0 - panel["lower_score"]

    panel["benchmark_score"] = (
        0.50 * panel["size_score"] + 0.50 * panel["bp_score"]
    )
    panel["research_score"] = (
        0.50 * panel["benchmark_score"]
        + 0.25 * panel["upper_score"]
        + 0.25 * panel["lower_score"]
    )
    return panel


def select_top_fraction(panel: pd.DataFrame, score_col: str) -> pd.DataFrame:
    """Select approximately the top fraction each week, breaking ties by code."""
    panel = panel.copy()
    panel["n_stocks"] = panel.groupby("trade_date")["stock_code"].transform("size")
    panel["top_n"] = np.ceil(panel["n_stocks"] * TOP_FRACTION).astype(int)

    panel = panel.sort_values(
        ["trade_date", score_col, "stock_code"],
        ascending=[True, False, True],
    )
    panel["rank_in_date"] = panel.groupby("trade_date").cumcount() + 1
    panel["selected"] = panel["rank_in_date"] <= panel["top_n"]
    return panel


# -----------------------------------------------------------------------------
# Weekly returns
# -----------------------------------------------------------------------------
def build_weekly_return_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Return next-week returns for every stock from week-end close to week-end close."""
    weekly = df.loc[
        df["is_week_end"], ["stock_code", "trade_date", "adjusted_close"]
    ].copy()
    weekly = weekly.drop_duplicates(["trade_date", "stock_code"], keep="last")

    close_wide = weekly.pivot(
        index="trade_date", columns="stock_code", values="adjusted_close"
    ).sort_index()

    next_close = close_wide.shift(-1, axis=0)
    returns = next_close.div(close_wide).sub(1.0)
    returns = returns.replace([np.inf, -np.inf], np.nan)
    return returns


def portfolio_weekly_returns(
    selected_panel: pd.DataFrame,
    return_matrix: pd.DataFrame,
    score_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Average selected-stock returns each period and retain holdings details."""
    selected_panel = select_top_fraction(selected_panel, score_col)
    selected = selected_panel.loc[selected_panel["selected"]].copy()

    weekly_dates = list(return_matrix.index)
    next_date = dict(zip(weekly_dates[:-1], weekly_dates[1:]))

    records: list[dict] = []
    holding_records: list[dict] = []

    for signal_date, group in selected.groupby("trade_date", sort=True):
        next_week = next_date.get(signal_date)
        if next_week is None:
            continue

        codes = group["stock_code"].tolist()
        # Return matrix is indexed by signal date; value is next-week return.

        one_week = return_matrix.loc[signal_date].reindex(codes).dropna()
        records.append(
            {
                "signal_date": signal_date,
                "return_date": next_week,
                "portfolio_return": float(one_week.mean()),
                "n_selected": int(len(codes)),
                "n_with_return": int(one_week.size),
                "coverage": float(one_week.size / len(codes)) if codes else np.nan,
            }
        )

        for code in codes:
            holding_records.append(
                {
                    "signal_date": signal_date,
                    "return_date": next_week,
                    "stock_code": code,
                    "score": float(group.loc[group["stock_code"] == code, score_col].iloc[0]),
                }
            )

    weekly = pd.DataFrame(records)
    if weekly.empty:
        raise ValueError("No portfolio returns were produced.")

    weekly = weekly.set_index("return_date").sort_index()
    weekly.index.name = "trade_date"
    holdings = pd.DataFrame(holding_records)
    return weekly, holdings


def build_index_returns(df: pd.DataFrame) -> pd.Series:
    """Build CSI 300 week-end close-to-close returns."""
    index_weekly = (
        df.loc[df["is_week_end"], ["trade_date", "csi300_close"]]
        .drop_duplicates("trade_date")
        .set_index("trade_date")
        .sort_index()["csi300_close"]
    )
    return index_weekly.pct_change()


# -----------------------------------------------------------------------------
# Performance metrics
# -----------------------------------------------------------------------------
def performance_metrics(returns: pd.Series) -> dict[str, float]:
    """Annualized return/volatility, Sharpe ratio, and maximum drawdown."""
    returns = returns.dropna().astype(float)
    if returns.empty:
        return {
            "annual_return": np.nan,
            "annual_volatility": np.nan,
            "sharpe_ratio": np.nan,
            "max_drawdown": np.nan,
            "total_return": np.nan,
            "win_rate": np.nan,
            "n_weeks": 0,
        }

    nav = (1.0 + returns).cumprod()
    n_weeks = len(returns)
    total_return = float(nav.iloc[-1] - 1.0)
    annual_return = float(nav.iloc[-1] ** (ANNUAL_WEEKS / n_weeks) - 1.0)
    annual_volatility = float(returns.std(ddof=1) * np.sqrt(ANNUAL_WEEKS))
    sharpe_ratio = (
        float((annual_return - RISK_FREE_RATE) / annual_volatility)
        if annual_volatility > 0
        else np.nan
    )

    nav_with_start = np.concatenate([[1.0], nav.to_numpy(dtype=float)])
    running_max = np.maximum.accumulate(nav_with_start)
    drawdown = nav_with_start / running_max - 1.0
    max_drawdown = float(drawdown.min())

    return {
        "annual_return": annual_return,
        "annual_volatility": annual_volatility,
        "sharpe_ratio": sharpe_ratio,
        "max_drawdown": max_drawdown,
        "total_return": total_return,
        "win_rate": float((returns > 0).mean()),
        "n_weeks": int(n_weeks),
    }


def build_performance_table(results: pd.DataFrame) -> pd.DataFrame:
    """Summarize the three required return series."""
    rows = []
    for column, label in [
        ("csi300", "CSI300"),
        ("benchmark", "Size+BP benchmark"),
        ("research", "Research model"),
    ]:
        row = {"series": label}
        row.update(performance_metrics(results[column]))
        rows.append(row)
    return pd.DataFrame(rows).set_index("series")


def build_excess_table(results: pd.DataFrame, performance: pd.DataFrame) -> pd.DataFrame:
    """Weekly and annualized excess returns against the required comparators."""
    series_map = {
        "csi300": "CSI300",
        "benchmark": "Size+BP benchmark",
        "research": "Research model",
    }

    rows = []
    comparisons = [
        ("benchmark", "csi300", "Benchmark - CSI300"),
        ("research", "csi300", "Research - CSI300"),
        ("research", "benchmark", "Research - Benchmark"),
    ]

    for left, right, label in comparisons:
        excess = results[left] - results[right]
        annual_excess = (
            performance.loc[series_map[left], "annual_return"]
            - performance.loc[series_map[right], "annual_return"]
        )
        rows.append(
            {
                "comparison": label,
                "mean_weekly_excess": float(excess.mean()),
                "weekly_excess_volatility": float(excess.std(ddof=1)),
                "annualized_excess_return": float(annual_excess),
                "positive_week_ratio": float((excess > 0).mean()),
                "n_weeks": int(excess.notna().sum()),
            }
        )

    return pd.DataFrame(rows).set_index("comparison")


# -----------------------------------------------------------------------------
# Main routine
# -----------------------------------------------------------------------------
def run_backtest() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading data ...")
    df = load_data(DATA_PATH)

    print("Building week-end panel ...")
    panel = add_factor_scores(build_weekly_panel(df))
    csi_returns = build_index_returns(df)
    return_matrix = build_weekly_return_matrix(df)

    print("Running benchmark model ...")
    benchmark_weekly, benchmark_holdings = portfolio_weekly_returns(
        panel, return_matrix, "benchmark_score"
    )

    print("Running research model ...")
    research_weekly, research_holdings = portfolio_weekly_returns(
        panel, return_matrix, "research_score"
    )

    results = pd.DataFrame(index=research_weekly.index)
    results.index.name = "trade_date"
    results["csi300"] = csi_returns.reindex(results.index)
    results["benchmark"] = benchmark_weekly["portfolio_return"].reindex(results.index)
    results["research"] = research_weekly["portfolio_return"].reindex(results.index)
    results["benchmark_coverage"] = benchmark_weekly["coverage"].reindex(results.index)
    results["research_coverage"] = research_weekly["coverage"].reindex(results.index)
    results["benchmark_n_selected"] = benchmark_weekly["n_selected"].reindex(results.index)
    results["research_n_selected"] = research_weekly["n_selected"].reindex(results.index)

    results = results.dropna(subset=["csi300", "benchmark", "research"])
    nav = (1.0 + results[["csi300", "benchmark", "research"]]).cumprod() * 100.0

    performance = build_performance_table(results)
    excess = build_excess_table(results, performance)

    results.to_csv(OUTPUT_DIR / "weekly_backtest_results.csv", encoding="utf-8-sig")
    nav.to_csv(OUTPUT_DIR / "weekly_nav.csv", encoding="utf-8-sig")
    performance.to_csv(OUTPUT_DIR / "performance_summary.csv", encoding="utf-8-sig")
    excess.to_csv(OUTPUT_DIR / "excess_summary.csv", encoding="utf-8-sig")
    benchmark_holdings.to_csv(
        OUTPUT_DIR / "benchmark_holdings.csv", index=False, encoding="utf-8-sig"
    )
    research_holdings.to_csv(
        OUTPUT_DIR / "research_holdings.csv", index=False, encoding="utf-8-sig"
    )

    print("\nBacktest period:", results.index.min().date(), "to", results.index.max().date())
    print("Number of weekly returns:", len(results))
    print("\nPerformance summary:")
    print(performance.round(4).to_string())
    print("\nExcess-return summary:")
    print(excess.round(4).to_string())
    print("\nOutputs saved to:", OUTPUT_DIR)

    return results, performance, excess


if __name__ == "__main__":
    run_backtest()

##绘图
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# 解决中文显示和负号显示
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 10.5

NAV_PATH = Path(
    r"D:\Users\Administrator\Desktop\backtest_outputs\weekly_nav.csv"
)
OUT_PATH = Path(
    r"D:\Users\Administrator\Desktop\backtest_outputs\part42_nav.png"
)

nav = pd.read_csv(NAV_PATH, parse_dates=["trade_date"])
nav = nav.set_index("trade_date")

fig, ax = plt.subplots(figsize=(10.5, 4.94), dpi=300)

series = [
    ("csi300", "沪深300", "#7F7F7F", 1.45),
    ("benchmark", "Size+BP基准模型", "#C00000", 1.65),
    ("research", "研究模型", "#1F4E79", 1.65),
]

for col, label, color, linewidth in series:
    ax.plot(
        nav.index,
        nav[col],
        label=label,
        color=color,
        linewidth=linewidth,
    )

ax.axhline(
    100,
    color="#999999",
    linestyle="--",
    linewidth=0.9,
    alpha=0.75,
)

ax.set_xlabel("日期")
ax.set_ylabel("累计净值（起点=100）")

ax.xaxis.set_major_locator(mdates.YearLocator(2))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.set_xlim(nav.index.min(), nav.index.max())

ax.grid(axis="y", color="#D9D9D9", linewidth=0.7, alpha=0.65)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color("#666666")
ax.spines["bottom"].set_color("#666666")
ax.legend(loc="upper left", frameon=False, ncol=3)

fig.tight_layout()
fig.savefig(
    OUT_PATH,
    dpi=300,
    bbox_inches="tight",
    facecolor="white",
)
plt.close(fig)

print("图片已保存：", OUT_PATH)




#Robustness checks
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# -----------------------------------------------------------------------------
# Settings
# -----------------------------------------------------------------------------
DATA_PATH = Path(
    r"D:\Users\Administrator\Desktop\案例实务分析大作月\backtest_data.parquet"
)
OUTPUT_DIR = Path(
    os.environ.get(
        "ROBUSTNESS_OUTPUT_DIR",
        r"D:\Users\Administrator\Desktop\backtest_outputs",
    )
)

ANNUAL_WEEKS = 52
RISK_FREE_RATE = 0.0
BASE_TOP_FRACTION = 0.20

USECOLS = [
    "stock_code",
    "trade_date",
    "adjusted_close",
    "csi300_close",
    "is_week_end",
    "eligible",
    "size",
    "bp",
    "weighted_upper_shadow",
    "weighted_lower_shadow",
]
FACTOR_COLS = [
    "size",
    "bp",
    "weighted_upper_shadow",
    "weighted_lower_shadow",
]


# -----------------------------------------------------------------------------
# Data and scores
# -----------------------------------------------------------------------------
def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    df = pq.read_table(path, columns=USECOLS).to_pandas()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df["stock_code"] = df["stock_code"].astype(str).str.zfill(6)
    return df


def build_score_panel(df: pd.DataFrame) -> pd.DataFrame:
    panel = df.loc[
        df["is_week_end"] & df["eligible"],
        ["stock_code", "trade_date", *FACTOR_COLS],
    ].copy()
    panel = panel.dropna(subset=FACTOR_COLS)
    panel = panel.drop_duplicates(["trade_date", "stock_code"], keep="last")
    panel = panel.sort_values(["trade_date", "stock_code"]).reset_index(drop=True)

    def pct_rank(series: pd.Series) -> pd.Series:
        n = int(series.notna().sum())
        if n <= 1:
            return pd.Series(np.nan, index=series.index, dtype=float)
        return (series.rank(method="average") - 1.0) / (n - 1.0)

    panel["size_score"] = panel.groupby("trade_date")["size"].transform(pct_rank)
    panel["bp_score"] = panel.groupby("trade_date")["bp"].transform(pct_rank)
    panel["upper_score"] = panel.groupby("trade_date")[
        "weighted_upper_shadow"
    ].transform(pct_rank)
    panel["lower_score"] = panel.groupby("trade_date")[
        "weighted_lower_shadow"
    ].transform(pct_rank)

    panel["size_score"] = 1.0 - panel["size_score"]
    panel["upper_score"] = 1.0 - panel["upper_score"]
    panel["lower_score"] = 1.0 - panel["lower_score"]

    panel["benchmark_score"] = (
        0.50 * panel["size_score"] + 0.50 * panel["bp_score"]
    )
    panel["research_score"] = (
        0.50 * panel["benchmark_score"]
        + 0.25 * panel["upper_score"]
        + 0.25 * panel["lower_score"]
    )
    return panel


def build_weekly_close(df: pd.DataFrame) -> pd.DataFrame:
    weekly = df.loc[
        df["is_week_end"], ["stock_code", "trade_date", "adjusted_close"]
    ].copy()
    weekly = weekly.drop_duplicates(["trade_date", "stock_code"], keep="last")
    return weekly.pivot(
        index="trade_date", columns="stock_code", values="adjusted_close"
    ).sort_index()


def build_index_weekly(df: pd.DataFrame) -> pd.Series:
    return (
        df.loc[df["is_week_end"], ["trade_date", "csi300_close"]]
        .drop_duplicates("trade_date")
        .set_index("trade_date")
        .sort_index()["csi300_close"]
    )


# -----------------------------------------------------------------------------
# Signal calendars
# -----------------------------------------------------------------------------
def weekly_signals(panel: pd.DataFrame) -> list[pd.Timestamp]:
    return sorted(panel["trade_date"].unique().tolist())


def biweekly_signals(panel: pd.DataFrame) -> list[pd.Timestamp]:
    dates = weekly_signals(panel)
    return dates[::2]


def monthly_signals(panel: pd.DataFrame) -> list[pd.Timestamp]:
    s = pd.Series(weekly_signals(panel))
    return s.groupby(s.dt.to_period("M")).max().tolist()


# -----------------------------------------------------------------------------
# Generic simulation
# -----------------------------------------------------------------------------
def select_portfolio(
    date_panel: pd.DataFrame,
    score_col: str,
    top_fraction: float,
) -> pd.DataFrame:
    ordered = date_panel.sort_values(
        [score_col, "stock_code"], ascending=[False, True]
    )
    n_select = max(1, int(np.ceil(len(ordered) * top_fraction)))
    return ordered.iloc[:n_select].copy()


def simulate(
    panel: pd.DataFrame,
    weekly_close: pd.DataFrame,
    index_weekly: pd.Series,
    score_col: str,
    signal_dates: list[pd.Timestamp],
    top_fraction: float,
    periods_per_year: int,
    cost_rate: float = 0.0,
) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    """Run a long-only equal-weight strategy over selected signal dates."""
    panel_by_date = {d: g for d, g in panel.groupby("trade_date", sort=False)}
    records = []
    previous_codes: set[str] = set()

    for i in range(len(signal_dates) - 1):
        signal_date = signal_dates[i]
        next_date = signal_dates[i + 1]
        candidates = panel_by_date.get(signal_date)
        if candidates is None or candidates.empty:
            continue

        selected = select_portfolio(candidates, score_col, top_fraction)
        codes = selected["stock_code"].tolist()
        current_codes = set(codes)

        # Equal-weight one-way turnover relative to the previous selection.
        if not previous_codes:
            turnover = 1.0
        else:
            all_codes = current_codes | previous_codes
            w_new = {c: 1.0 / len(current_codes) for c in current_codes}
            w_old = {c: 1.0 / len(previous_codes) for c in previous_codes}
            turnover = 0.5 * sum(
                abs(w_new.get(c, 0.0) - w_old.get(c, 0.0))
                for c in all_codes
            )

        p0 = weekly_close.loc[signal_date].reindex(codes)
        p1 = weekly_close.loc[next_date].reindex(codes)
        stock_returns = (p1 / p0 - 1.0).replace([np.inf, -np.inf], np.nan)
        valid_returns = stock_returns.dropna()

        gross_return = float(valid_returns.mean())
        net_return = gross_return - 2.0 * cost_rate * turnover

        index_ret = float(
            index_weekly.loc[next_date] / index_weekly.loc[signal_date] - 1.0
        )

        records.append(
            {
                "trade_date": next_date,
                "portfolio_return": net_return,
                "gross_return": gross_return,
                "csi300_return": index_ret,
                "turnover": turnover,
                "n_selected": len(codes),
                "n_with_return": valid_returns.size,
                "coverage": valid_returns.size / len(codes),
            }
        )
        previous_codes = current_codes

    detail = pd.DataFrame(records).set_index("trade_date").sort_index()
    metrics = performance_metrics(detail["portfolio_return"], periods_per_year)
    return detail["portfolio_return"], detail["csi300_return"], pd.Series(metrics)


def performance_metrics(returns: pd.Series, periods_per_year: int) -> dict[str, float]:
    returns = returns.dropna().astype(float)
    nav = (1.0 + returns).cumprod()
    n_periods = len(returns)
    total_return = float(nav.iloc[-1] - 1.0)
    annual_return = float(nav.iloc[-1] ** (periods_per_year / n_periods) - 1.0)
    annual_vol = float(returns.std(ddof=1) * np.sqrt(periods_per_year))
    sharpe = (
        float((annual_return - RISK_FREE_RATE) / annual_vol)
        if annual_vol > 0
        else np.nan
    )
    nav_values = np.concatenate([[1.0], nav.to_numpy(dtype=float)])
    drawdown = nav_values / np.maximum.accumulate(nav_values) - 1.0
    return {
        "annual_return": annual_return,
        "annual_volatility": annual_vol,
        "sharpe_ratio": sharpe,
        "max_drawdown": float(drawdown.min()),
        "total_return": total_return,
        "n_periods": n_periods,
    }


# -----------------------------------------------------------------------------
# Robustness checks
# -----------------------------------------------------------------------------
def selection_fraction_check(
    panel: pd.DataFrame,
    weekly_close: pd.DataFrame,
    index_weekly: pd.Series,
) -> pd.DataFrame:
    rows = []
    dates = weekly_signals(panel)
    for fraction in [0.10, 0.20, 0.30]:
        bench_ret, _, bench_metrics = simulate(
            panel,
            weekly_close,
            index_weekly,
            "benchmark_score",
            dates,
            fraction,
            52,
        )
        res_ret, _, res_metrics = simulate(
            panel,
            weekly_close,
            index_weekly,
            "research_score",
            dates,
            fraction,
            52,
        )
        rows.append(
            {
                "selection_fraction": fraction,
                "benchmark_annual_return": bench_metrics["annual_return"],
                "research_annual_return": res_metrics["annual_return"],
                "benchmark_sharpe": bench_metrics["sharpe_ratio"],
                "research_sharpe": res_metrics["sharpe_ratio"],
                "benchmark_max_drawdown": bench_metrics["max_drawdown"],
                "research_max_drawdown": res_metrics["max_drawdown"],
                "annual_excess": res_metrics["annual_return"]
                - bench_metrics["annual_return"],
            }
        )
    return pd.DataFrame(rows).set_index("selection_fraction")


def rebalance_frequency_check(
    panel: pd.DataFrame,
    weekly_close: pd.DataFrame,
    index_weekly: pd.Series,
) -> pd.DataFrame:
    calendars = {
        "Weekly": (weekly_signals(panel), 52),
        "Biweekly": (biweekly_signals(panel), 26),
        "Monthly": (monthly_signals(panel), 12),
    }
    rows = []
    for label, (dates, periods_per_year) in calendars.items():
        bench_ret, _, bench_metrics = simulate(
            panel,
            weekly_close,
            index_weekly,
            "benchmark_score",
            dates,
            BASE_TOP_FRACTION,
            periods_per_year,
        )
        res_ret, _, res_metrics = simulate(
            panel,
            weekly_close,
            index_weekly,
            "research_score",
            dates,
            BASE_TOP_FRACTION,
            periods_per_year,
        )
        rows.append(
            {
                "frequency": label,
                "benchmark_annual_return": bench_metrics["annual_return"],
                "research_annual_return": res_metrics["annual_return"],
                "benchmark_sharpe": bench_metrics["sharpe_ratio"],
                "research_sharpe": res_metrics["sharpe_ratio"],
                "benchmark_max_drawdown": bench_metrics["max_drawdown"],
                "research_max_drawdown": res_metrics["max_drawdown"],
                "annual_excess": res_metrics["annual_return"]
                - bench_metrics["annual_return"],
                "n_rebalances": bench_metrics["n_periods"],
            }
        )
    return pd.DataFrame(rows).set_index("frequency")


def transaction_cost_check(
    panel: pd.DataFrame,
    weekly_close: pd.DataFrame,
    index_weekly: pd.Series,
) -> pd.DataFrame:
    dates = weekly_signals(panel)
    # Gross returns and turnover are identical across fee levels.
    bench_gross, _, _ = simulate(
        panel,
        weekly_close,
        index_weekly,
        "benchmark_score",
        dates,
        BASE_TOP_FRACTION,
        52,
        cost_rate=0.0,
    )
    res_gross, _, _ = simulate(
        panel,
        weekly_close,
        index_weekly,
        "research_score",
        dates,
        BASE_TOP_FRACTION,
        52,
        cost_rate=0.0,
    )

    # Recover turnover by a small auxiliary simulation helper.
    def turnovers(score_col: str) -> pd.Series:
        panel_by_date = {d: g for d, g in panel.groupby("trade_date", sort=False)}
        prev = set()
        vals = []
        idx = []
        for i in range(len(dates) - 1):
            d, nd = dates[i], dates[i + 1]
            g = panel_by_date.get(d)
            if g is None or g.empty:
                continue
            sel = select_portfolio(g, score_col, BASE_TOP_FRACTION)
            cur = set(sel["stock_code"])
            if not prev:
                t = 1.0
            else:
                all_codes = cur | prev
                wn = {c: 1 / len(cur) for c in cur}
                wo = {c: 1 / len(prev) for c in prev}
                t = 0.5 * sum(abs(wn.get(c, 0) - wo.get(c, 0)) for c in all_codes)
            vals.append(t)
            idx.append(nd)
            prev = cur
        return pd.Series(vals, index=pd.to_datetime(idx))

    bench_turn = turnovers("benchmark_score")
    res_turn = turnovers("research_score")

    rows = []
    for cost in [0.0, 0.001, 0.002, 0.003]:
        # Align turnover to the return dates.
        bench_net = bench_gross - 2.0 * cost * bench_turn.reindex(bench_gross.index).fillna(0)
        res_net = res_gross - 2.0 * cost * res_turn.reindex(res_gross.index).fillna(0)
        bench_metrics = performance_metrics(bench_net, 52)
        res_metrics = performance_metrics(res_net, 52)
        rows.append(
            {
                "one_way_cost_bps": cost * 10000,
                "benchmark_annual_return": bench_metrics["annual_return"],
                "research_annual_return": res_metrics["annual_return"],
                "benchmark_sharpe": bench_metrics["sharpe_ratio"],
                "research_sharpe": res_metrics["sharpe_ratio"],
                "annual_excess": res_metrics["annual_return"]
                - bench_metrics["annual_return"],
                "benchmark_avg_turnover": bench_turn.mean(),
                "research_avg_turnover": res_turn.mean(),
            }
        )
    return pd.DataFrame(rows).set_index("one_way_cost_bps")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def run_robustness_checks() -> dict[str, pd.DataFrame]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading data ...")
    df = load_data(DATA_PATH)
    print("Building scores and weekly prices ...")
    panel = build_score_panel(df)
    weekly_close = build_weekly_close(df)
    index_weekly = build_index_weekly(df)

    print("1/3 Selection-fraction robustness ...")
    selection = selection_fraction_check(panel, weekly_close, index_weekly)
    print("2/3 Rebalancing-frequency robustness ...")
    frequency = rebalance_frequency_check(panel, weekly_close, index_weekly)
    print("3/3 Transaction-cost robustness ...")
    costs = transaction_cost_check(panel, weekly_close, index_weekly)

    selection.to_csv(OUTPUT_DIR / "robustness_selection_fraction.csv", encoding="utf-8-sig")
    frequency.to_csv(OUTPUT_DIR / "robustness_rebalance_frequency.csv", encoding="utf-8-sig")
    costs.to_csv(OUTPUT_DIR / "robustness_transaction_cost.csv", encoding="utf-8-sig")

    print("\nSelection-fraction results:")
    print(selection.round(4).to_string())
    print("\nRebalancing-frequency results:")
    print(frequency.round(4).to_string())
    print("\nTransaction-cost results:")
    print(costs.round(4).to_string())
    print("\nOutputs saved to:", OUTPUT_DIR)

    return {
        "selection_fraction": selection,
        "rebalance_frequency": frequency,
        "transaction_cost": costs,
    }


if __name__ == "__main__":
    run_robustness_checks()


