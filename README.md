# A 股加权影线频率因子复现与回测附件

本目录收录课程论文、参考研报、整理后的 CSMAR 数据、Python 脚本和实证结果。论文包括日度影线因子检验和周度多因子选股回测。

- [课程论文《A 股加权影线频率因子的复现与多因子选股回测》](A股加权影线频率因子的复现与多因子选股回测.docx)
- [参考研报《因子选股系列：加权影线频率与 K 线形态因子》](20250823-西南证券-因子选股系列：加权影线频率与K线形态因子.pdf)

## 数据文件

数据存放在 `data_processed/`。两份分析样本基于同一套日行情和影线因子定义，按各自的检验或回测规则生成。

| 文件 | 内容和用途 |
| --- | --- |
| [stock_daily.parquet](data_processed/stock_daily.parquet) | 个股日行情底表，含开高低收、昨收参考价、复权收盘价、成交量、总市值、市净率和交易状态等。两份分析样本都从这里出发。 |
| [listing.parquet](data_processed/listing.parquet) | 股票上市日期，供日度因子检验样本进行上市年限筛选。周度数据准备脚本直接使用行情底表中的上市日期字段。 |
| [suspension.parquet](data_processed/suspension.parquet) | 停复牌明细，用于还原停牌区间和判断相关交易日的状态。 |
| [csi300_daily.csv](data_processed/csi300_daily.csv) | 沪深300日收盘点位，也用于确定市场交易日和每周最后一个交易日。 |
| [validity_sample.parquet](data_processed/validity_sample.parquet) | 日度因子检验样本，共 10,601,014 条股票日观测，含两个影线因子和未来 20 个交易日收益。 |
| [backtest_data.parquet](data_processed/backtest_data.parquet) | 周度回测用表，共 12,316,584 条股票日记录。保留日行情和停牌状态，并在符合条件的周度信号日提供 Size、BP 和两个影线因子。 |

## 脚本与运行顺序

在本附件目录运行 Python 脚本。主要依赖为 `numpy`、`pandas`、`pyarrow`、`scipy` 和 `matplotlib`。附件已包含两份分析样本，可以直接从检验或回测步骤开始。

| 脚本 | 读取和生成的内容 |
| --- | --- |
| [prepare_validity.py](prepare_validity.py) | 读取个股日行情、上市日期、停复牌和指数数据，生成 `validity_sample.parquet` 及筛选数量统计。 |
| [factor_tests.py](factor_tests.py) | 读取 `validity_sample.parquet` 和 `csi300_daily.csv`，计算 Rank IC、十组收益、相关性和截面回归，输出至 `factor_results/`。 |
| [plot_factor_tests.py](plot_factor_tests.py) | 读取 `factor_results/` 的统计 CSV，导出论文图 1–6 的 PNG 和 PDF。 |
| [prepare_backtest_data.py](prepare_backtest_data.py) | 读取个股日行情、停复牌和指数数据，生成 `backtest_data.parquet`。 |
| [backtest_multifactor.py](backtest_multifactor.py) | 读取 `backtest_data.parquet`，比较沪深300、Size＋BP 基准组合以及加入影线因子的研究组合，生成周度结果、净值图和稳健性检验表。 |

- **因子检验**。需要重建样本时先运行 `prepare_validity.py`，再依次运行 `factor_tests.py` 和 `plot_factor_tests.py`。
- **周度回测**。需要重建样本时先运行 `prepare_backtest_data.py`，再运行 `backtest_multifactor.py`。当前回测脚本在文件中部重复导入了 `from __future__ import annotations`，直接运行会报语法错误。重新运行前，保留文件开头的导入，并把脚本里的桌面输入和输出路径统一指向本目录的 `data_processed/backtest_data.parquet` 和 `backtest_outputs/`。

## 结果文件

| 论文内容 | 对应文件 |
| --- | --- |
| Rank IC、十组排序、相关性和截面回归 | [factor_results/](factor_results/) 下的 `ic_summary.csv`、`group_summary.csv`、`correlation_summary.csv` 和 `regression_summary.csv`，同目录还有逐期明细。 |
| 因子检验图 1–6 | [factor_results/figures/](factor_results/figures/) |
| 周度收益和净值 | [weekly_backtest_results.csv](backtest_outputs/weekly_backtest_results.csv)、[weekly_nav.csv](backtest_outputs/weekly_nav.csv) |
| 绩效和超额收益 | [performance_summary.csv](backtest_outputs/performance_summary.csv)、[excess_summary.csv](backtest_outputs/excess_summary.csv) |
| 三个组合的累计净值图（图 7） | [part42_nav.png](backtest_outputs/part42_nav.png) |
| 持仓和稳健性检验 | [backtest_outputs/](backtest_outputs/) 下的两份持仓明细，以及选股比例、调仓频率、交易成本三张检验表。 |
