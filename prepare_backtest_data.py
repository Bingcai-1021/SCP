"""整理周度多因子回测数据。"""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


DATA = Path(__file__).resolve().parent / "data_processed"
START, END = pd.Timestamp("2015-01-01"), pd.Timestamp("2026-11-20")
LOOKBACK, HALF_LIFE, THRESHOLD = 40, 20, 0.01
A_SHARES = [1, 4, 16, 32, 64]
ST_STATUS = [2, 3, 5, 6, 8, 9, 11, 12, 14, 15]
KEY = ["stock_code", "trade_date"]
KLINE = ["open", "high", "low", "close", "previous_close"]
FACTORS = ["size", "bp", "weighted_upper_shadow", "weighted_lower_shadow"]
WEIGHTS = 0.5 ** (np.arange(LOOKBACK) / HALF_LIFE)


def listing_cutoff(prices):
    batches = []
    columns = KEY + ["list_date", "market_type", "volume"]
    for batch in pq.ParquetFile(prices).iter_batches(columns=columns, batch_size=262144):
        frame = batch.to_pandas()
        traded = frame.market_type.isin(A_SHARES) & frame.volume.gt(0)
        batches.append(frame.loc[traded].groupby("stock_code")[["trade_date", "list_date"]].min())
    dates = pd.concat(batches).groupby(level=0).min()
    age_reference = dates.list_date.fillna(dates.trade_date).astype("datetime64[ns]")
    return age_reference + pd.DateOffset(months=6)


def history_factors(n_days, positions, prices, trades):
    o, h, l, c, prev = prices.T
    body_top, body_bottom = np.maximum(o, c), np.minimum(o, c)
    good = (trades & np.isfinite(prices).all(axis=1) & (body_bottom > 0) &
            (l > 0) & (prev > 0) & (h >= body_top) & (l <= body_bottom))
    traded = np.zeros(n_days, dtype=bool)
    valid = np.zeros(n_days, dtype=bool)
    traded[positions] = trades
    valid[positions] = good
    ones = np.ones(LOOKBACK, dtype=int)
    count = np.convolve(valid, ones)[:n_days]
    gaps = np.convolve(~traded, ones)[:n_days]
    factors = []
    for length in (h - body_top, body_bottom - l):
        signal = np.zeros(n_days, dtype=bool)
        signal[positions[good]] = np.round(length[good] / prev[good], 12) > THRESHOLD
        weighted = np.convolve(signal, WEIGHTS)[:n_days]
        factors.append(np.divide(weighted, count, out=np.full(n_days, np.nan), where=count > 0))
    return count, gaps, *factors


def build_year(prices, days, start, weeks, index_close, cutoff, suspensions):
    numeric = KLINE + ["adjusted_close", "volume", "market_cap_thousands", "pb"]
    columns = KEY + numeric + ["trade_status"]
    quotes = pd.read_parquet(prices, columns=columns, filters=[
        ("trade_date", ">=", days[0]), ("trade_date", "<=", days[-1]),
        ("market_type", "in", A_SHARES),
    ])
    quotes["trade_date"] = quotes.trade_date.astype("datetime64[ns]")
    quotes[numeric] = quotes[numeric].astype(float)
    flags = suspensions[suspensions.trade_date.between(days[0], days[-1])]
    frame = quotes.merge(flags, on=KEY, how="outer", validate="one_to_one")
    frame["is_suspended"] = frame.is_suspended.notna()
    frame["is_week_end"] = frame.trade_date.isin(weeks)
    frame["csi300_close"] = frame.trade_date.map(index_close)

    volume = frame.volume.to_numpy()
    trades = np.isfinite(volume) & (volume > 0) & ~frame.is_suspended.to_numpy()
    prices_array = frame[KLINE].to_numpy()
    o, _, _, c, _ = prices_array.T
    adjusted = frame.adjusted_close.to_numpy()
    has_close = trades & np.isfinite(adjusted) & (adjusted > 0)
    has_open = has_close & np.isfinite(o) & np.isfinite(c) & (o > 0) & (c > 0)
    adjusted_open = np.full(len(frame), np.nan)
    adjusted_open[has_open] = o[has_open] * (adjusted[has_open] / c[has_open])
    frame["adjusted_open"] = adjusted_open
    frame["adjusted_close"] = np.where(has_close, adjusted, np.nan)
    frame["has_usable_open"] = has_open
    frame["trade_status"] = frame.trade_status.astype("Int16")

    position = days.get_indexer(frame.trade_date)
    if (position < 0).any():
        raise ValueError("个股行情有日期不在交易日历中")
    cap, pb = frame[["market_cap_thousands", "pb"]].to_numpy().T
    possible = (
        frame.is_week_end.to_numpy() & trades & (position >= LOOKBACK - 1)
        & frame.trade_date.ge(start).to_numpy()
        & frame.trade_date.ge(frame.stock_code.map(cutoff)).to_numpy()
        & frame.trade_status.fillna(-1).ge(0).to_numpy() & ~frame.trade_status.isin(ST_STATUS).to_numpy()
        & np.isfinite(cap) & (cap > 0) & np.isfinite(pb) & (pb > 0)
    )
    eligible = np.zeros(len(frame), dtype=bool)
    factors = np.full((len(frame), len(FACTORS)), np.nan)
    for rows in frame.groupby("stock_code", sort=False).indices.values():
        candidates = rows[possible[rows]]
        if len(candidates) == 0:
            continue
        n, gaps, upper, lower = history_factors(len(days), position[rows], prices_array[rows], trades[rows])
        t = position[candidates]
        selected = candidates[(gaps[t] <= LOOKBACK // 4) & (n[t] > 0)]
        t = position[selected]
        eligible[selected] = True
        factors[selected] = np.column_stack((np.log(cap[selected]), 1 / pb[selected], upper[t], lower[t]))

    frame["eligible"] = eligible
    frame[FACTORS] = factors
    columns = KEY + ["open", "close", "adjusted_open", "adjusted_close", "volume", "trade_status",
                     "is_suspended", "has_usable_open", "csi300_close", "is_week_end", "eligible", *FACTORS]
    return frame.loc[frame.trade_date.ge(start), columns].sort_values(["trade_date", "stock_code"])


if __name__ == "__main__":
    prices = DATA / "stock_daily.parquet"
    index = pd.read_csv(DATA / "csi300_daily.csv", parse_dates=["trade_date"])
    index_close = index.set_index("trade_date").close.sort_index().loc[START:END]
    days = index_close.index
    week_end = days.to_series().groupby(days.to_period("W-FRI")).max()
    cutoff = listing_cutoff(prices)

    # 停牌日计入区间，复牌日不计。无复牌日期的区间延至样本末尾。
    events = pd.read_parquet(DATA / "suspension.parquet").query("event_type in [1, 3]")
    events = events.loc[events.stock_code.isin(cutoff.index)].dropna(subset=["suspension_date"])
    begins = days.searchsorted(events.suspension_date)
    ends = days.searchsorted(events.resumption_date.fillna(END + pd.Timedelta(days=1)))
    suspensions = pd.DataFrame(
        ((code, day) for code, i, j in zip(events.stock_code, begins, ends) for day in days[i:j]),
        columns=KEY,
    ).drop_duplicates().assign(is_suspended=True)

    # 逐年读取，年初额外保留 39 个交易日供因子计算。
    with TemporaryDirectory(dir=DATA) as folder:
        output = Path(folder) / "backtest_data.parquet"
        with ExitStack() as stack:
            writer = None
            for year in days.year.unique():
                start = pd.Timestamp(year, 1, 1)
                end = pd.Timestamp(year, 12, 31)
                i, j = days.searchsorted([start, end + pd.Timedelta(days=1)])
                frame = build_year(prices, days[max(0, i - LOOKBACK + 1):j], start,
                                   week_end, index_close, cutoff, suspensions)
                table = pa.Table.from_pandas(frame, preserve_index=False)
                if writer is None:
                    writer = stack.enter_context(pq.ParquetWriter(output, table.schema, compression="zstd"))
                writer.write_table(table)
                print(f"{year}: {len(frame):,} daily rows, {frame.eligible.sum():,} eligible signals", flush=True)
                del frame, table
        output.replace(DATA / output.name)
