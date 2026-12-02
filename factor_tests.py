"""影线因子检验。"""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data_processed"
OUT = ROOT / "factor_results"
FACTORS = ["upper", "lower"]
VARIABLES = FACTORS + ["size", "bp"]
MODELS = {
    "base": ["size", "bp"],
    "base_upper": ["size", "bp", "upper"],
    "base_lower": ["size", "bp", "lower"],
    "base_both": VARIABLES,
}
REPORT_END = pd.Timestamp("2025-07-31")
HOLD = 20
PER_YEAR = 252 / HOLD


def hac_mean(values, lag):
    """均值、Newey–West 标准误、t 值及正态近似双侧 p 值。"""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return (np.nan,) * 4
    mean = x.mean()
    d = x - mean
    lag = min(lag, n - 1)
    variance = d @ d / n
    for j in range(1, lag + 1):
        variance += 2 * (1 - j / (lag + 1)) * (d[j:] @ d[:-j]) / n
    se = np.sqrt(max(variance, 0) / n)
    t = mean / se if se > 0 else np.nan
    return mean, se, t, 2 * stats.norm.sf(abs(t))


def deciles(n):
    return np.arange(n) * 10 // n + 1


def export(frame, name, index=False):
    frame.to_csv(OUT / name, index=index, encoding="utf-8-sig")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    calendar = pd.DatetimeIndex(pd.read_csv(DATA / "csi300_daily.csv", parse_dates=["trade_date"])
                                ["trade_date"].drop_duplicates().sort_values())
    sample = DATA / "validity_sample.parquet"
    rename = {"weighted_upper_shadow": "upper", "weighted_lower_shadow": "lower",
              "forward_return_20d": "ret"}
    cols = ["trade_date", "exit_date", "stock_code", "market_cap_thousands", "pb", *rename]
    ic_rows, group_rows, corr_rows, reg_rows = [], [], [], []
    pairs = list(combinations(VARIABLES, 2))
    first_signal = None

    for year in range(2015, 2027):
        frame = pd.read_parquet(sample, columns=cols, filters=[
            ("trade_date", ">=", pd.Timestamp(year, 1, 1)),
            ("trade_date", "<", pd.Timestamp(year + 1, 1, 1)),
        ]).rename(columns=rename)
        frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=FACTORS + ["ret"])
        if frame.empty:
            continue
        first_signal = frame.trade_date.min() if first_signal is None else first_signal
        group_dates = calendar[calendar.get_loc(first_signal)::HOLD]
        for date, day in frame.groupby("trade_date", sort=True):
            exit_date = day.exit_date.iloc[0]
            index = calendar.get_loc(date)
            if exit_date != calendar[index + HOLD] or day.exit_date.nunique() != 1:
                raise ValueError(f"持有期日期有误：{date.date()}")

            # 每日 Rank IC。同值取平均排名。
            ranks = day[FACTORS + ["ret"]].rank()
            corr = ranks.corr()["ret"]
            ic_rows.append([date, exit_date, len(day), corr.upper, corr.lower])

            # 每隔 20 个交易日做一次等权十组排序。
            if date in group_dates and len(day) >= 10:
                for factor in FACTORS:
                    ordered = day.sort_values([factor, "stock_code"])
                    groups = deciles(len(ordered))
                    avg = ordered.groupby(groups)["ret"].mean()
                    group_rows.append([date, exit_date, factor, len(day), day.ret.mean(),
                                       *avg.reindex(range(1, 11)).tolist()])

            # 相关矩阵和四个回归规格使用同一组完整观测。
            control = day.loc[(day.market_cap_thousands > 0) & (day.pb > 0)].copy()
            control["size"] = np.log(control.market_cap_thousands)
            control["bp"] = 1 / control.pb
            control = control.dropna(subset=VARIABLES)
            x = control[VARIABLES].to_numpy(dtype=float)
            if len(x) < 30 or (x.std(axis=0) == 0).any():
                continue
            z = (x - x.mean(axis=0)) / x.std(axis=0)
            cross = z.T @ z / len(z)
            corr_rows.append([date, exit_date, len(z),
                              *[cross[VARIABLES.index(a), VARIABLES.index(b)] for a, b in pairs]])
            if np.linalg.matrix_rank(cross) != len(VARIABLES):
                continue
            y = control.ret.to_numpy(dtype=float)
            y = y - y.mean()  # 截面标准化后，中心化 y 等同于回归带截距。
            tss = y @ y
            if tss == 0:
                continue
            rhs = z.T @ y / len(z)
            for model, terms in MODELS.items():
                j = [VARIABLES.index(name) for name in terms]
                beta = np.linalg.solve(cross[np.ix_(j, j)], rhs[j])
                fit = z[:, j] @ beta
                r2 = 1 - ((y - fit) @ (y - fit)) / tss
                reg_rows.append({"trade_date": date, "exit_date": exit_date, "model": model,
                                 "n_stocks": len(z), "r2": r2, **dict(zip(terms, beta))})
        print(f"{year}: {len(frame):,} 条检验观测", flush=True)
        del frame

    ic = pd.DataFrame(ic_rows, columns=["trade_date", "exit_date", "n_stocks", *FACTORS])
    groups = pd.DataFrame(group_rows, columns=["trade_date", "exit_date", "factor", "n_stocks",
                                              "universe", *[f"g{i}" for i in range(1, 11)]])
    groups["spread"] = groups.g1 - groups.g10
    correlations = pd.DataFrame(corr_rows, columns=["trade_date", "exit_date", "n_stocks",
                                                     *[f"{a}_{b}" for a, b in pairs]])
    regression = pd.DataFrame(reg_rows)
    export(ic, "ic_daily.csv")
    export(groups, "group_returns.csv")
    export(correlations, "correlation_daily.csv")
    export(regression, "regression_daily.csv")

    ic_stats, group_stats, correlation_stats, regression_stats = [], [], [], []
    for sample_name in ("full", "common", "extension"):
        # 按持有期截止日界定同期；扩展期以信号日晚于原研报截止日为准。
        def sample_rows(frame):
            if sample_name == "common":
                return frame[frame.exit_date <= REPORT_END]
            if sample_name == "extension":
                return frame[frame.trade_date > REPORT_END]
            return frame

        dates = ic.trade_date.isin(group_dates)
        for stride, selected in (("daily", ic), ("20d", ic[dates])):
            for factor in FACTORS:
                rows = sample_rows(selected).dropna(subset=[factor])
                x = rows[factor]
                mean, se, t, p = hac_mean(x, 19 if stride == "daily" else 3)
                sd = x.std()
                ic_stats.append([sample_name, stride, factor, len(x), rows.trade_date.min(),
                                 rows.trade_date.max(), rows.exit_date.max(), rows.n_stocks.sum(),
                                 mean, sd, mean / sd, (x > 0).mean(), (x < 0).mean(),
                                 (abs(x) > 0.02).mean(), mean-1.96*se, mean+1.96*se, t, p])

        for factor, rows in sample_rows(groups).groupby("factor"):
            for name in [f"g{i}" for i in range(1, 11)] + ["universe", "spread"]:
                x = rows[name]
                mean, se, t, p = hac_mean(x, 3)
                vol = x.std()
                # G1−G10 用算术年化，分组收益用复利年化。
                if name == "spread":
                    ann, drawdown = mean * PER_YEAR, np.nan
                else:
                    nav = np.r_[1, (1 + x).cumprod().to_numpy()]
                    ann = nav[-1] ** (PER_YEAR / len(x)) - 1
                    drawdown = (1 - nav / np.maximum.accumulate(nav)).max()
                group_stats.append([sample_name, factor, name, len(x), mean, mean-1.96*se,
                                    mean+1.96*se, ann, vol * np.sqrt(PER_YEAR),
                                    mean / vol * np.sqrt(PER_YEAR), drawdown, (x > 0).mean(), t, p])

        selected_corr = sample_rows(correlations)
        matrix = pd.DataFrame(np.eye(4), index=VARIABLES, columns=VARIABLES)
        for a, b in pairs:
            matrix.loc[a, b] = matrix.loc[b, a] = selected_corr[f"{a}_{b}"].mean()
        matrix.insert(0, "n_dates", len(selected_corr))
        matrix.insert(0, "sample", sample_name)
        matrix.insert(0, "factor", matrix.index)
        correlation_stats.append(matrix)

        for model, rows in sample_rows(regression).groupby("model"):
            for term in MODELS[model]:
                mean, se, t, p = hac_mean(rows[term], 19)
                regression_stats.append([sample_name, model, term, len(rows), rows.n_stocks.sum(),
                                         mean, mean-1.96*se, mean+1.96*se, t, p, rows.r2.mean()])

    export(pd.DataFrame(ic_stats, columns=["sample", "stride", "factor", "n_dates",
           "first_signal", "last_signal", "last_exit", "n_obs", "mean", "std", "icir",
           "positive", "negative", "abs_gt_002", "ci_low", "ci_high", "t_hac", "p_hac"]),
           "ic_summary.csv")
    export(pd.DataFrame(group_stats, columns=["sample", "factor", "group", "n_periods",
           "mean_20d", "ci_low", "ci_high", "annual_return", "annual_vol", "sharpe",
           "max_drawdown", "win_rate", "t_hac", "p_hac"]), "group_summary.csv")
    export(pd.concat(correlation_stats, ignore_index=True), "correlation_summary.csv")
    export(pd.DataFrame(regression_stats, columns=["sample", "model", "term", "n_dates",
           "n_obs", "mean_beta", "ci_low", "ci_high", "t_hac", "p_hac", "mean_r2"]),
           "regression_summary.csv")
