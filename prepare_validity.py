"""生成加权上下影线的有效性检验样本。"""

from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


DATA = Path(__file__).resolve().parent / "data_processed"
START, END = pd.Timestamp("2015-01-01"), pd.Timestamp("2026-11-20")
LOOKBACK, HOLDING, HALF_LIFE = 40, 20, 20
SHADOW_THRESHOLD = 0.01
A_SHARES = [1, 4, 16, 32, 64]
ST_STATUS = [2, 3, 5, 6, 8, 9, 11, 12, 14, 15]
PRICES = ["open", "high", "low", "close", "previous_close", "adjusted_close", "volume"]
BASE_COLUMNS = ["stock_code", "trade_date", "market_type", "trade_status", *PRICES,
                "market_cap_thousands", "pb", "csi300_close"]
METRIC_TYPES = {
    "weighted_upper_shadow": "float64",
    "weighted_lower_shadow": "float64",
    "forward_return_20d": "float64",
    "valid_shadow_days": "int16",
    "lookback_suspension_days": "int16",
    "forward_suspension_days": "int16",
    "lookback_unobserved_days": "int16",
    "forward_unobserved_days": "int16",
}


def listing_age_reference(path):
    """已知上市日优先。首个实际交易日给出上市日期的上界。"""
    first_dates = []
    columns = ["stock_code", "trade_date", "market_type", "volume"]
    for batch in pq.ParquetFile(path).iter_batches(columns=columns, batch_size=262144):
        rows = batch.to_pandas()
        traded = rows["market_type"].isin(A_SHARES) & rows["volume"].gt(0)
        first_dates.append(rows.loc[traded].groupby("stock_code")["trade_date"].min())
    first = pd.concat(first_dates).groupby(level=0).min()
    listing = pd.read_parquet(DATA / "listing.parquet").set_index("stock_code")["list_date"]
    reference = pd.DataFrame({"list_date": listing, "first_observed_trade": first})
    reference["age_reference_date"] = reference["list_date"].fillna(reference["first_observed_trade"])
    reference["listing_age_eligible_date"] = reference["age_reference_date"] + pd.DateOffset(months=6)
    return reference


def interval_days(calendar, intervals):
    """停牌日计入区间，复牌日排除。重叠区间按日去重。"""
    delta = np.zeros(len(calendar) + 1, dtype=int)
    if intervals is not None:
        starts, ends = np.searchsorted(calendar, intervals).T
        np.add.at(delta, starts, 1)
        np.add.at(delta, ends, -1)
    return np.cumsum(delta[:-1]) > 0


def rolling_sum(values, width):
    total = np.r_[0, np.cumsum(values)]
    ends = np.arange(1, len(total))
    return total[ends] - total[np.maximum(ends - width, 0)]


def forward_sum(values, width):
    result = np.zeros(len(values), dtype=int)
    result[:-width] = rolling_sum(values, width)[width:]
    return result


def factor_frequency(signal, valid_days, weights):
    weighted = np.convolve(signal, weights, mode="full")[:len(signal)]
    return np.divide(weighted, valid_days, out=np.full(len(signal), np.nan), where=valid_days > 0)


def stock_metrics(calendar, positions, bars, intervals, weights):
    open_, high, low, close, previous, adjusted, volume = bars.T
    n = len(calendar)
    suspended = interval_days(calendar, intervals)
    traded = np.zeros(n, dtype=bool)
    traded[positions] = np.isfinite(volume) & (volume > 0)
    unobserved = ~traded & ~suspended
    tradable = traded & ~suspended

    upper_body, lower_body = np.maximum(open_, close), np.minimum(open_, close)
    valid = (tradable[positions] & np.isfinite(bars[:, :5]).all(axis=1)
             & (lower_body > 0) & (low > 0) & (previous > 0)
             & (high >= upper_body) & (low <= lower_body))
    valid_days = np.zeros(n, dtype=bool)
    valid_days[positions[valid]] = True
    valid_count = rolling_sum(valid_days, LOOKBACK)
    upper = np.zeros(n, dtype=bool)
    lower = np.zeros(n, dtype=bool)
    upper[positions[valid]] = np.round((high[valid] - upper_body[valid]) / previous[valid], 12) > SHADOW_THRESHOLD
    lower[positions[valid]] = np.round((lower_body[valid] - low[valid]) / previous[valid], 12) > SHADOW_THRESHOLD

    adjusted_open, adjusted_end = np.full(n, np.nan), np.full(n, np.nan)
    can_exit = tradable[positions] & np.isfinite(adjusted) & (adjusted > 0)
    can_enter = can_exit & np.isfinite(open_) & np.isfinite(close) & (open_ > 0) & (close > 0)
    adjusted_open[positions[can_enter]] = open_[can_enter] * (adjusted[can_enter] / close[can_enter])
    adjusted_end[positions[can_exit]] = adjusted[can_exit]
    next_return = np.full(n, np.nan)
    if n > HOLDING:
        next_return[:-HOLDING] = adjusted_end[HOLDING:] / adjusted_open[1:n - HOLDING + 1] - 1

    return tradable, {
        "weighted_upper_shadow": factor_frequency(upper, valid_count, weights),
        "weighted_lower_shadow": factor_frequency(lower, valid_count, weights),
        "forward_return_20d": next_return,
        "valid_shadow_days": valid_count,
        "lookback_suspension_days": rolling_sum(suspended, LOOKBACK),
        "forward_suspension_days": forward_sum(suspended, HOLDING),
        "lookback_unobserved_days": rolling_sum(unobserved, LOOKBACK),
        "forward_unobserved_days": forward_sum(unobserved, HOLDING),
    }


def select_year(prices, calendar, start, end, listing, suspension, weights):
    start, end = start.to_datetime64(), end.to_datetime64()
    left = calendar.searchsorted(start)
    right = calendar.searchsorted(end, side="right")
    days = calendar[max(0, left - LOOKBACK + 1):right + HOLDING]
    filters = [("trade_date", ">=", pd.Timestamp(days[0])), ("trade_date", "<=", pd.Timestamp(days[-1])),
               ("market_type", "in", A_SHARES)]
    frame = pd.read_parquet(prices, columns=BASE_COLUMNS, filters=filters)
    dates = frame["trade_date"].to_numpy(dtype="datetime64[ns]")
    positions = days.searchsorted(dates)
    bars = frame[PRICES].to_numpy(dtype=float)
    status = frame["trade_status"].fillna(-1).to_numpy(dtype=int)
    cutoff = frame["stock_code"].map(listing["listing_age_eligible_date"]).to_numpy()
    selected = np.zeros(len(frame), dtype=bool)
    derived = {name: np.zeros(len(frame), dtype=dtype) for name, dtype in METRIC_TYPES.items()}
    counts = Counter()

    for code, rows in frame.groupby("stock_code", sort=False).indices.items():
        pos = positions[rows]
        tradable, data = stock_metrics(days, pos, bars[rows], suspension.get(code), weights)
        history_gaps = data["lookback_suspension_days"] + data["lookback_unobserved_days"]
        future_gaps = data["forward_suspension_days"] + data["forward_unobserved_days"]
        keep = (dates[rows] >= start) & (dates[rows] <= end)
        counts["a_share_rows"] += int(keep.sum())
        rules = (
            ("after_st_filter", (status[rows] >= 0) & ~np.isin(status[rows], ST_STATUS)),
            ("after_listing_age", dates[rows] >= cutoff[rows]),
            ("after_signal_day_trade", tradable[pos]),
            ("after_full_lookback", pos >= LOOKBACK - 1),
            ("after_lookback_suspension", history_gaps[pos] <= LOOKBACK // 4),
            ("after_valid_prices", data["valid_shadow_days"][pos] > 0),
            ("after_full_forward_window", pos + HOLDING < len(days)),
            ("after_forward_suspension", future_gaps[pos] <= HOLDING // 4),
            ("eligible_rows", np.isfinite(data["forward_return_20d"][pos])),
        )
        for name, rule in rules:
            keep &= rule
            counts[name] += int(keep.sum())
        selected[rows[keep]] = True
        for name in derived:
            derived[name][rows[keep]] = data[name][pos[keep]]

    result = frame.loc[selected].copy()
    result = result.join(listing[["list_date", "age_reference_date", "listing_age_eligible_date"]],
                         on="stock_code")
    result["listing_date_source"] = np.where(result["list_date"].notna(), "csmar", "first_observed_trade")
    result["entry_date"] = days[positions[selected] + 1]
    result["exit_date"] = days[positions[selected] + HOLDING]
    for name, values in derived.items():
        result[name] = values[selected]
    counts["eligible_using_first_trade"] = int(result["list_date"].isna().sum())
    return result, counts


def main():
    prices = DATA / "stock_daily.parquet"
    index = pd.read_csv(DATA / "csi300_daily.csv", parse_dates=["trade_date"])
    calendar = np.sort(index.loc[index["trade_date"].le(END), "trade_date"].unique())
    listing = listing_age_reference(prices)
    events = pd.read_parquet(DATA / "suspension.parquet").query("event_type in [1, 3]")
    suspension = {code: group[["suspension_date", "resumption_date"]].to_numpy()
                  for code, group in events.groupby("stock_code")}
    weights = 0.5 ** (np.arange(LOOKBACK) / HALF_LIFE)
    audit = []

    with TemporaryDirectory(prefix=".validity-", dir=DATA) as folder:
        sample = Path(folder) / "validity_sample.parquet"
        with ExitStack() as stack:
            writer = None
            for year in range(START.year, END.year + 1):
                start = max(START, pd.Timestamp(year, 1, 1))
                end = min(END, pd.Timestamp(year, 12, 31))
                result, counts = select_year(prices, calendar, start, end, listing, suspension, weights)
                audit.append({"year": year, **counts})
                table = pa.Table.from_pandas(result, preserve_index=False)
                if writer is None:
                    writer = stack.enter_context(pq.ParquetWriter(sample, table.schema))
                writer.write_table(table)
                print(f"{year}: {len(result):,} / {counts['a_share_rows']:,}", flush=True)
                del result, table
        summary = Path(folder) / "validity_screening.csv"
        pd.DataFrame(audit).to_csv(summary, index=False, encoding="utf-8-sig")
        sample.replace(DATA / sample.name)
        summary.replace(DATA / summary.name)


if __name__ == "__main__":
    main()
