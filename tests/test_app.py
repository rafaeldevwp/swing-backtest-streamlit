import math
import sys
import unittest
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app


def make_df(closes, opens=None, highs=None, lows=None):
    closes = np.asarray(closes, dtype=float)
    opens = np.asarray(opens if opens is not None else closes, dtype=float)
    highs = np.asarray(highs if highs is not None else np.maximum(opens, closes) * 1.01, dtype=float)
    lows = np.asarray(lows if lows is not None else np.minimum(opens, closes) * 0.99, dtype=float)
    index = pd.bdate_range("2020-01-01", periods=len(closes))
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": 1_000_000.0},
        index=index,
    )


class TestNormalization(unittest.TestCase):
    def test_normalize_tickers_b3_and_global(self):
        self.assertEqual(
            app.normalize_tickers("petr4, VALE3.SA\nAAPL; MSFT petr4"),
            ["PETR4.SA", "VALE3.SA", "AAPL", "MSFT"],
        )
        self.assertEqual(app.normalize_tickers("PETR4", auto_b3_suffix=False), ["PETR4"])

    def test_normalize_download_multiindex(self):
        index = pd.bdate_range("2024-01-01", periods=3)
        raw = pd.DataFrame(
            {
                ("PETR4.SA", "Open"): [10, 11, 12],
                ("PETR4.SA", "High"): [11, 12, 13],
                ("PETR4.SA", "Low"): [9, 10, 11],
                ("PETR4.SA", "Close"): [10.5, 11.5, 12.5],
                ("PETR4.SA", "Volume"): [100, 200, 300],
                ("AAPL", "Open"): [100, 101, 102],
                ("AAPL", "High"): [101, 102, 103],
                ("AAPL", "Low"): [99, 100, 101],
                ("AAPL", "Close"): [100.5, 101.5, 102.5],
                ("AAPL", "Volume"): [1000, 2000, 3000],
            },
            index=index,
        )
        data = app.normalize_download(raw, ["PETR4.SA", "AAPL", "XXXX"])
        self.assertEqual(list(data["PETR4.SA"].columns), ["open", "high", "low", "close", "volume"])
        self.assertEqual(len(data["AAPL"]), 3)
        self.assertTrue(data["XXXX"].empty)


class TestIndicatorsAndSignals(unittest.TestCase):
    def test_all_strategies_produce_boolean_signals(self):
        data = app.synthetic_data(["TEST"], date(2020, 1, 1), date(2024, 12, 31))["TEST"]
        for strategy_id in app.STRATEGIES:
            signals = app.strategy_signals(data, strategy_id)
            self.assertEqual(list(signals.columns), ["entry", "exit"])
            self.assertTrue(signals.dtypes.eq(bool).all(), strategy_id)
            self.assertEqual(len(signals), len(data))

    def test_rsi_bounds(self):
        close = pd.Series(np.linspace(10, 30, 100))
        values = app.rsi(close, 2).dropna()
        self.assertTrue(values.between(0, 100).all())
        self.assertGreater(values.iloc[-1], 90)

    def test_donchian_uses_only_previous_bars(self):
        closes = [10] * 25 + [11, 11]
        highs = [10.1] * 25 + [11.1, 11.1]
        df = make_df(closes, highs=highs, lows=[9.9] * 27)
        signals = app.strategy_signals(df, "donchian")
        # O rompimento é detectado no fechamento do dia 25, não antes.
        self.assertFalse(signals["entry"].iloc[:25].any())
        self.assertTrue(signals["entry"].iloc[25])


class TestExecution(unittest.TestCase):
    def test_entry_executes_next_open_not_signal_close(self):
        # EMA cross precisa de histórico; usa Donchian com rompimento conhecido.
        closes = [10] * 25 + [11, 12, 12, 12]
        opens = [10] * 25 + [10.5, 20.0, 12, 12]  # abertura seguinte bem diferente
        df = make_df(closes, opens=opens, highs=np.maximum(opens, closes) * 1.001,
                     lows=np.minimum(opens, closes) * 0.999)
        result = app.run_backtest(
            df, "TEST", "donchian",
            app.BacktestConfig(stop_loss_pct=None, take_profit_pct=None, cost_pct=0),
        )
        self.assertGreaterEqual(len(result["trades"]), 1)
        first = result["trades"].iloc[0]
        self.assertEqual(first["entry_date"], df.index[26])
        self.assertEqual(first["entry_price"], 20.0)

    def test_stop_wins_when_stop_and_take_touch_same_bar(self):
        closes = [10] * 25 + [11, 11, 11]
        opens = [10] * 25 + [10.5, 11, 11]
        highs = [10.1] * 25 + [11.1, 13, 11.1]   # take de +10% tocado
        lows = [9.9] * 25 + [10.4, 9, 10.9]      # stop de -10% tocado no mesmo candle
        df = make_df(closes, opens=opens, highs=highs, lows=lows)
        result = app.run_backtest(
            df, "TEST", "donchian",
            app.BacktestConfig(stop_loss_pct=10, take_profit_pct=10, cost_pct=0),
        )
        first = result["trades"].iloc[0]
        self.assertEqual(first["exit_reason"], "Stop loss")
        self.assertAlmostEqual(first["exit_price"], 9.9)

    def test_gap_through_stop_exits_at_open(self):
        closes = [10] * 25 + [11, 11, 8]
        opens = [10] * 25 + [10.5, 11, 8]
        df = make_df(closes, opens=opens,
                     highs=np.maximum(opens, closes) * 1.001,
                     lows=np.minimum(opens, closes) * 0.999)
        result = app.run_backtest(
            df, "TEST", "donchian",
            app.BacktestConfig(stop_loss_pct=10, take_profit_pct=None, cost_pct=0),
        )
        first = result["trades"].iloc[0]
        self.assertEqual(first["exit_reason"], "Stop loss (gap)")
        self.assertEqual(first["exit_price"], 8.0)

    def test_costs_reduce_trade_return(self):
        data = app.synthetic_data(["TEST"], date(2020, 1, 1), date(2024, 12, 31))["TEST"]
        free = app.run_backtest(data, "TEST", "ema_cross",
                                app.BacktestConfig(cost_pct=0, stop_loss_pct=None, take_profit_pct=None))
        costly = app.run_backtest(data, "TEST", "ema_cross",
                                  app.BacktestConfig(cost_pct=0.5, stop_loss_pct=None, take_profit_pct=None))
        self.assertEqual(len(free["trades"]), len(costly["trades"]))
        if len(free["trades"]):
            self.assertLess(costly["metrics"]["final_capital"], free["metrics"]["final_capital"])

    def test_risk_sizing_never_exceeds_capital(self):
        data = app.synthetic_data(["TEST"], date(2020, 1, 1), date(2024, 12, 31))["TEST"]
        result = app.run_backtest(
            data, "TEST", "donchian",
            app.BacktestConfig(sizing_mode="risk", risk_pct=1.0, stop_loss_pct=5,
                               take_profit_pct=None, cost_pct=0.1),
        )
        if not result["trades"].empty:
            self.assertTrue((result["trades"]["invested"] <= 100_000 * 1.0001).all())


class TestMetrics(unittest.TestCase):
    def test_metrics_known_values(self):
        index = pd.bdate_range("2024-01-01", periods=4)
        equity = pd.Series([100, 110, 99, 120], index=index, dtype=float)
        buy_hold = pd.Series([100, 105, 105, 110], index=index, dtype=float)
        trades = pd.DataFrame(
            {"pnl": [30.0, -10.0, 20.0], "return_pct": [30.0, -10.0, 20.0]}
        )
        metrics = app.compute_metrics(equity, buy_hold, trades, 100.0, exposure_days=2, total_days=4)
        self.assertAlmostEqual(metrics["total_return_pct"], 20.0)
        self.assertAlmostEqual(metrics["alpha_pct"], 10.0)
        self.assertAlmostEqual(metrics["profit_factor"], 5.0)
        self.assertAlmostEqual(metrics["win_rate_pct"], 200 / 3)
        self.assertAlmostEqual(metrics["max_drawdown_pct"], -10.0)
        self.assertEqual(metrics["trades"], 3)
        self.assertAlmostEqual(metrics["exposure_pct"], 50.0)

    def test_score_penalizes_small_sample(self):
        base = {
            "sharpe": 1.0, "sortino": 1.5, "profit_factor": 2.0,
            "alpha_pct": 20.0, "max_drawdown_pct": -10.0, "trades": 30,
        }
        small = dict(base, trades=5)
        self.assertAlmostEqual(app.adjusted_score(small), app.adjusted_score(base) * 0.5)
        self.assertTrue(math.isfinite(app.adjusted_score(dict(base, profit_factor=math.inf))))

    def test_best_by_ticker_prefers_enough_trades(self):
        summary = pd.DataFrame(
            [
                {"ticker": "AAA", "strategy": "S1", "indicator": "I1", "score": 90,
                 "total_return_pct": 50, "alpha_pct": 10, "profit_factor": 3,
                 "win_rate_pct": 60, "max_drawdown_pct": -5, "sharpe": 2,
                 "sortino": 3, "trades": 3, "low_trades": True},
                {"ticker": "AAA", "strategy": "S2", "indicator": "I2", "score": 40,
                 "total_return_pct": 20, "alpha_pct": 5, "profit_factor": 1.8,
                 "win_rate_pct": 55, "max_drawdown_pct": -8, "sharpe": 1,
                 "sortino": 1.5, "trades": 25, "low_trades": False},
            ]
        )
        best = app.best_by_ticker(summary)
        self.assertEqual(best.iloc[0]["strategy"], "S2")

    def test_matrix_runs_all_strategies_on_synthetic(self):
        data = app.synthetic_data(["AAA", "BBB"], date(2020, 1, 1), date(2024, 12, 31))
        results, errors = app.run_matrix(data, list(app.STRATEGIES), app.BacktestConfig())
        self.assertEqual(len(results), 2 * len(app.STRATEGIES))
        self.assertEqual(errors, [])
        summary = app.summarize_results(results)
        for column in ["total_return_pct", "alpha_pct", "profit_factor", "win_rate_pct",
                       "max_drawdown_pct", "sharpe", "sortino", "trades", "score"]:
            self.assertIn(column, summary.columns)
            self.assertTrue(np.isfinite(summary[column].replace(np.inf, np.nan).dropna()).all())


if __name__ == "__main__":
    unittest.main()
