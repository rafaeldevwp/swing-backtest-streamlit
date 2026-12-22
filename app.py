"""
Laboratório de Backtest Sistemático — Swing Trade Diário (1D)

Aplicação Streamlit para comparar estratégias clássicas em ações da B3 e do
mercado global.

Premissas centrais (também exibidas na interface):
- somente posições compradas, uma posição por vez em cada ativo;
- sinais são calculados no fechamento e executados na abertura do pregão
  seguinte (sem look-ahead bias);
- stop/take são verificados intrabar; se ambos forem tocados no mesmo candle,
  o stop é executado primeiro (hipótese conservadora);
- gap através do stop/take sai na abertura, não no preço teórico;
- custo operacional é aplicado na entrada e na saída;
- parâmetros das estratégias são fixos: não há otimização no período testado.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Callable

import numpy as np
import pandas as pd

try:  # Permite importar e testar a lógica quantitativa sem a UI instalada.
    import streamlit as st
except ImportError:  # pragma: no cover - exercitado apenas sem Streamlit
    st = None  # type: ignore[assignment]

try:
    import plotly.graph_objects as go
except ImportError:  # pragma: no cover
    go = None  # type: ignore[assignment]


TRADING_DAYS = 252
MIN_TRADES_RECOMMENDED = 15


def _cache_data(*dargs: Any, **dkwargs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Usa st.cache_data quando disponível; fora da UI, é um decorador neutro."""

    if st is None:
        def identity(fn: Callable[..., Any]) -> Callable[..., Any]:
            return fn

        return identity
    return st.cache_data(*dargs, **dkwargs)


@dataclass(frozen=True)
class BacktestConfig:
    initial_capital: float = 100_000.0
    cost_pct: float = 0.10  # por lado: entrada e saída
    stop_loss_pct: float | None = 8.0
    take_profit_pct: float | None = 16.0
    sizing_mode: str = "capital"  # "capital" ou "risk"
    allocation_pct: float = 100.0
    risk_pct: float = 1.0

    def validate(self) -> None:
        if self.initial_capital <= 0:
            raise ValueError("O capital inicial deve ser positivo.")
        if not 0 <= self.cost_pct < 100:
            raise ValueError("O custo operacional deve estar entre 0% e 100%.")
        if self.stop_loss_pct is not None and not 0 < self.stop_loss_pct < 100:
            raise ValueError("O stop loss deve estar entre 0% e 100%.")
        if self.take_profit_pct is not None and self.take_profit_pct <= 0:
            raise ValueError("O take profit deve ser positivo.")
        if not 0 < self.allocation_pct <= 100:
            raise ValueError("A alocação deve estar entre 0% e 100% (sem alavancagem).")
        if self.sizing_mode not in {"capital", "risk"}:
            raise ValueError("Modo de dimensionamento inválido.")
        if self.sizing_mode == "risk" and not 0 < self.risk_pct <= 100:
            raise ValueError("O risco por trade deve estar entre 0% e 100%.")


STRATEGIES: dict[str, dict[str, str]] = {
    "ifr2": {
        "name": "IFR(2) Reversão",
        "indicator": "IFR(2) + EMA(200)",
        "description": (
            "Compra quando IFR(2) < 10 e preço > EMA(200). Sai quando o "
            "fechamento supera a máxima dos 2 dias anteriores ou IFR(2) > 70."
        ),
    },
    "ema_cross": {
        "name": "Cruzamento EMA 9/21",
        "indicator": "EMA(9) × EMA(21)",
        "description": "Compra no cruzamento altista da EMA(9) sobre a EMA(21); sai no cruzamento baixista.",
    },
    "bollinger": {
        "name": "Bollinger 20/2 Reversão",
        "indicator": "Bandas de Bollinger (20, 2)",
        "description": (
            "Compra ao fechar abaixo da banda inferior; sai ao fechar de volta "
            "na média central de 20 períodos ou acima dela."
        ),
    },
    "donchian": {
        "name": "Breakout Donchian 20/10",
        "indicator": "Canal de Donchian",
        "description": (
            "Compra ao fechar acima da máxima dos 20 dias anteriores; sai ao "
            "fechar abaixo da mínima dos 10 dias anteriores."
        ),
    },
    "macd": {
        "name": "MACD + EMA(200)",
        "indicator": "MACD(12,26,9) + EMA(200)",
        "description": (
            "Compra quando o MACD cruza acima da linha de sinal com preço > "
            "EMA(200); sai no cruzamento do MACD abaixo do sinal."
        ),
    },
    "stochastic": {
        "name": "Estocástico Lento 14/3/3",
        "indicator": "Estocástico lento (14,3,3)",
        "description": (
            "Compra quando o %K lento sai da sobrevenda cruzando 20 para cima; "
            "sai quando cruza 80 para baixo."
        ),
    },
    "squeeze": {
        "name": "Squeeze Bollinger/Keltner",
        "indicator": "Bollinger × Keltner + ATR",
        "description": (
            "Compra na expansão após compressão (Bollinger dentro de Keltner nos "
            "5 pregões anteriores) com fechamento acima da EMA(20) e da máxima dos 5 dias anteriores; "
            "sai ao fechar abaixo da EMA(20)."
        ),
    },
}


# ---------------------------------------------------------------------------
# Entrada e normalização de dados
# ---------------------------------------------------------------------------

_B3_PATTERN = re.compile(r"^[A-Z]{4}\d{1,2}$")


def normalize_tickers(raw: str, auto_b3_suffix: bool = True) -> list[str]:
    """Normaliza tickers separados por vírgula, ponto e vírgula ou quebra de linha."""

    tickers: list[str] = []
    for token in re.split(r"[\s,;]+", raw.strip().upper()):
        if not token:
            continue
        if auto_b3_suffix and _B3_PATTERN.match(token):
            token = f"{token}.SA"
        if token not in tickers:
            tickers.append(token)
    return tickers


def _clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    out = df.copy()
    out.columns = [str(c).strip().lower() for c in out.columns]
    # yfinance pode devolver "adj close"; com auto_adjust=True o close já vem ajustado.
    rename = {"adj close": "close"}
    out = out.rename(columns={k: v for k, v in rename.items() if k in out.columns and v not in out.columns})
    for col in ["open", "high", "low", "close", "volume"]:
        if col not in out.columns:
            out[col] = np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out[["open", "high", "low", "close", "volume"]]
    out.index = pd.to_datetime(out.index)
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_localize(None)
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    out = out.dropna(subset=["open", "high", "low", "close"])
    out = out[(out[["open", "high", "low", "close"]] > 0).all(axis=1)]
    out["volume"] = out["volume"].fillna(0)
    return out


def normalize_download(raw: pd.DataFrame, tickers: list[str]) -> dict[str, pd.DataFrame]:
    """Converte os formatos usuais do yfinance em {ticker: OHLCV}."""

    result: dict[str, pd.DataFrame] = {}
    if raw is None or raw.empty:
        return {ticker: _clean_ohlcv(pd.DataFrame()) for ticker in tickers}

    if isinstance(raw.columns, pd.MultiIndex):
        level0 = [str(x) for x in raw.columns.get_level_values(0)]
        level1 = [str(x) for x in raw.columns.get_level_values(1)]
        for ticker in tickers:
            if ticker in level0:
                result[ticker] = _clean_ohlcv(raw[ticker])
            elif ticker in level1:
                result[ticker] = _clean_ohlcv(raw.xs(ticker, axis=1, level=1))
            else:
                result[ticker] = _clean_ohlcv(pd.DataFrame())
        return result

    # Um único ticker: colunas são os campos OHLCV.
    if len(tickers) == 1:
        result[tickers[0]] = _clean_ohlcv(raw)
    else:
        for ticker in tickers:
            result[ticker] = _clean_ohlcv(pd.DataFrame())
    return result


@_cache_data(ttl=3600, show_spinner=False)
def download_data(
    tickers: tuple[str, ...], start: date, end: date
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Baixa dados diários ajustados via yfinance, com cache de 1 hora."""

    errors: list[str] = []
    try:
        import yfinance as yf
    except ImportError:
        return {}, ["Pacote yfinance não instalado. Rode: pip install -r requirements.txt"]

    # yfinance trata `end` como exclusivo; somamos um dia para incluir a data final.
    end_exclusive = end + timedelta(days=1)
    session = None
    try:
        from curl_cffi import requests as curl_requests

        session = curl_requests.Session(impersonate="chrome")
    except Exception:
        session = None  # yfinance cria a própria sessão.
    data: dict[str, pd.DataFrame] = {}
    try:
        raw = yf.download(
            list(tickers),
            start=start.isoformat(),
            end=end_exclusive.isoformat(),
            interval="1d",
            auto_adjust=True,
            actions=False,
            group_by="ticker",
            threads=False,
            progress=False,
            timeout=20,
            session=session,
        )
        data = normalize_download(raw, list(tickers))
    except Exception as exc:  # download em lote falhou: tenta um a um abaixo
        errors.append(f"Download em lote falhou ({exc}); tentando ticker a ticker.")

    for ticker in tickers:
        if ticker in data and not data[ticker].empty:
            continue
        try:
            raw_one = yf.download(
                ticker,
                start=start.isoformat(),
                end=end_exclusive.isoformat(),
                interval="1d",
                auto_adjust=True,
                actions=False,
                threads=False,
                progress=False,
                timeout=20,
                session=session,
            )
            one = normalize_download(raw_one, [ticker]).get(ticker, pd.DataFrame())
            if one.empty:
                errors.append(f"{ticker}: nenhum dado retornado (rede/timeout, ticker inválido ou sem histórico no período).")
            data[ticker] = one
        except Exception as exc:
            data[ticker] = _clean_ohlcv(pd.DataFrame())
            errors.append(f"{ticker}: falha no download ({exc}).")

    return data, errors


def synthetic_data(tickers: list[str], start: date, end: date) -> dict[str, pd.DataFrame]:
    """Dados sintéticos determinísticos para demonstração/teste sem rede.

    Não representam nenhum ativo real e são identificados como sintéticos na UI.
    """

    index = pd.bdate_range(start=start, end=end)
    result: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        seed = int(hashlib.sha256(ticker.encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        drift = rng.normal(0.0004, 0.0003)
        cycle = 0.0012 * np.sin(np.arange(len(index)) / 17.0 + seed % 10)
        returns = rng.normal(drift, 0.016, len(index)) + cycle
        close = 50.0 * np.exp(np.cumsum(returns))
        open_ = np.empty_like(close)
        open_[0] = close[0] * (1 + rng.normal(0, 0.004))
        open_[1:] = close[:-1] * (1 + rng.normal(0, 0.004, len(index) - 1))
        spread = np.abs(rng.normal(0.008, 0.004, len(index)))
        high = np.maximum(open_, close) * (1 + spread)
        low = np.minimum(open_, close) * (1 - spread)
        volume = rng.integers(500_000, 5_000_000, len(index)).astype(float)
        result[ticker] = pd.DataFrame(
            {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
            index=index,
        )
    return result


# ---------------------------------------------------------------------------
# Indicadores (vetorizados)
# ---------------------------------------------------------------------------

def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def rsi(close: pd.Series, period: int = 2) -> pd.Series:
    """RSI de Wilder."""

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - (100 / (1 + rs))
    out = out.where(avg_loss != 0, 100.0)
    out = out.where(~((avg_gain == 0) & (avg_loss == 0)), 50.0)
    return out


def atr(df: pd.DataFrame, period: int = 20) -> pd.Series:
    prev_close = df["close"].shift(1)
    true_range = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return true_range.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def bollinger_bands(close: pd.Series, period: int = 20, deviations: float = 2.0):
    middle = close.rolling(period).mean()
    # Desvio populacional (ddof=0), convenção usual das Bandas de Bollinger.
    std = close.rolling(period).std(ddof=0)
    return middle - deviations * std, middle, middle + deviations * std


def stochastic_slow(df: pd.DataFrame, k_period: int = 14, k_smooth: int = 3, d_smooth: int = 3):
    lowest = df["low"].rolling(k_period).min()
    highest = df["high"].rolling(k_period).max()
    raw_k = 100 * (df["close"] - lowest) / (highest - lowest).replace(0, np.nan)
    slow_k = raw_k.rolling(k_smooth).mean()
    slow_d = slow_k.rolling(d_smooth).mean()
    return slow_k, slow_d


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return macd_line, signal_line


def _crossed_above(a: pd.Series, b: pd.Series | float) -> pd.Series:
    b_series = pd.Series(b, index=a.index, dtype=float) if np.isscalar(b) else b
    return (a > b_series) & (a.shift(1) <= b_series.shift(1))


def _crossed_below(a: pd.Series, b: pd.Series | float) -> pd.Series:
    b_series = pd.Series(b, index=a.index, dtype=float) if np.isscalar(b) else b
    return (a < b_series) & (a.shift(1) >= b_series.shift(1))


def strategy_signals(df: pd.DataFrame, strategy_id: str) -> pd.DataFrame:
    """Sinais de entrada/saída calculados no fechamento de cada pregão.

    A execução acontece na abertura seguinte, dentro de `run_backtest`.
    """

    if strategy_id not in STRATEGIES:
        raise ValueError(f"Estratégia desconhecida: {strategy_id}")

    close, high, low = df["close"], df["high"], df["low"]
    entry = pd.Series(False, index=df.index)
    exit_ = pd.Series(False, index=df.index)

    if strategy_id == "ifr2":
        value = rsi(close, 2)
        trend = ema(close, 200)
        entry = (value < 10) & (close > trend)
        exit_ = (close > high.shift(1).rolling(2).max()) | (value > 70)

    elif strategy_id == "ema_cross":
        fast, slow = ema(close, 9), ema(close, 21)
        entry = _crossed_above(fast, slow)
        exit_ = _crossed_below(fast, slow)

    elif strategy_id == "bollinger":
        lower, middle, _upper = bollinger_bands(close, 20, 2.0)
        entry = close < lower
        exit_ = close >= middle

    elif strategy_id == "donchian":
        entry = close > high.shift(1).rolling(20).max()
        exit_ = close < low.shift(1).rolling(10).min()

    elif strategy_id == "macd":
        macd_line, signal_line = macd(close)
        trend = ema(close, 200)
        entry = _crossed_above(macd_line, signal_line) & (close > trend)
        exit_ = _crossed_below(macd_line, signal_line)

    elif strategy_id == "stochastic":
        slow_k, _slow_d = stochastic_slow(df, 14, 3, 3)
        entry = _crossed_above(slow_k, 20.0)
        exit_ = _crossed_below(slow_k, 80.0)

    elif strategy_id == "squeeze":
        lower_bb, middle, upper_bb = bollinger_bands(close, 20, 2.0)
        center = ema(close, 20)
        width = 1.5 * atr(df, 20)
        upper_kc, lower_kc = center + width, center - width
        squeeze_on = ((upper_bb < upper_kc) & (lower_bb > lower_kc)).fillna(False).astype(bool)
        # Janela curta após a compressão: exigir o rompimento exatamente no
        # primeiro dia de expansão gerava quase nenhum sinal em dados diários.
        recent_squeeze = squeeze_on.shift(1).rolling(5).max().fillna(0).astype(bool)
        entry = (
            ~squeeze_on
            & recent_squeeze
            & (close > center)
            & (close > high.shift(1).rolling(5).max())
        )
        exit_ = close < center

    signals = pd.DataFrame({"entry": entry, "exit": exit_}, index=df.index)
    return signals.fillna(False).astype(bool)


# ---------------------------------------------------------------------------
# Motor de backtest
# ---------------------------------------------------------------------------

def run_backtest(
    df: pd.DataFrame,
    ticker: str,
    strategy_id: str,
    config: BacktestConfig,
) -> dict[str, Any]:
    """Executa uma estratégia em um ativo.

    Indicadores e sinais são vetorizados; a execução é uma máquina de estados
    barra a barra porque stop/take intrabar e posição aberta são dependentes
    do caminho. Com dados diários isso é rápido e evita look-ahead.
    """

    config.validate()
    data = _clean_ohlcv(df)
    if data.empty:
        raise ValueError(f"{ticker}: sem dados válidos para backtest.")

    signals = strategy_signals(data, strategy_id)
    cost = config.cost_pct / 100.0
    cash = float(config.initial_capital)
    shares = 0.0
    position: dict[str, Any] | None = None
    pending_entry = False
    pending_exit = False
    trades: list[dict[str, Any]] = []
    equity_values: list[float] = []
    exposure_days = 0

    def close_position(exit_date: pd.Timestamp, exit_price: float, reason: str, bar_index: int) -> None:
        nonlocal cash, shares, position
        assert position is not None
        proceeds = shares * exit_price * (1 - cost)
        invested = position["invested"]
        pnl = proceeds - invested
        trades.append(
            {
                "ticker": ticker,
                "strategy_id": strategy_id,
                "strategy": STRATEGIES[strategy_id]["name"],
                "entry_date": position["entry_date"],
                "entry_price": position["entry_price"],
                "exit_date": exit_date,
                "exit_price": float(exit_price),
                "shares": shares,
                "invested": invested,
                "proceeds": proceeds,
                "pnl": pnl,
                "return_pct": (proceeds / invested - 1) * 100 if invested else np.nan,
                "bars_held": bar_index - position["entry_index"] + 1,
                "exit_reason": reason,
            }
        )
        cash += proceeds
        shares = 0.0
        position = None

    for i, (timestamp, bar) in enumerate(data.iterrows()):
        open_price = float(bar["open"])

        # 1) Executa na abertura os sinais gerados no fechamento anterior.
        if pending_exit and position is not None:
            close_position(timestamp, open_price, "Sinal de saída", i)
            pending_exit = False
            pending_entry = False
        elif pending_entry and position is None:
            stop_price = (
                open_price * (1 - config.stop_loss_pct / 100)
                if config.stop_loss_pct is not None
                else None
            )
            take_price = (
                open_price * (1 + config.take_profit_pct / 100)
                if config.take_profit_pct is not None
                else None
            )
            max_shares = cash / (open_price * (1 + cost)) if open_price > 0 else 0.0
            if config.sizing_mode == "risk" and stop_price is not None:
                risk_cash = cash * config.risk_pct / 100
                # Risco por ação inclui o custo estimado de entrada e saída.
                risk_per_share = (open_price - stop_price) + cost * (open_price + stop_price)
                desired = risk_cash / risk_per_share if risk_per_share > 0 else 0.0
                shares = min(max_shares, desired)
            else:
                shares = max_shares * config.allocation_pct / 100

            if shares > 0:
                invested = shares * open_price * (1 + cost)
                cash -= invested
                position = {
                    "entry_date": timestamp,
                    "entry_index": i,
                    "entry_price": open_price,
                    "invested": invested,
                    "stop_price": stop_price,
                    "take_price": take_price,
                }
            pending_entry = False

        # 2) Stop/take intrabar, inclusive no dia da entrada.
        if position is not None:
            exposure_days += 1
            stop_price = position["stop_price"]
            take_price = position["take_price"]
            exit_price: float | None = None
            reason = ""
            if stop_price is not None and open_price <= stop_price:
                exit_price, reason = open_price, "Stop loss (gap)"
            elif take_price is not None and open_price >= take_price:
                exit_price, reason = open_price, "Take profit (gap)"
            elif stop_price is not None and float(bar["low"]) <= stop_price:
                # Se stop e take forem tocados no mesmo candle, stop primeiro.
                exit_price, reason = stop_price, "Stop loss"
            elif take_price is not None and float(bar["high"]) >= take_price:
                exit_price, reason = take_price, "Take profit"
            if exit_price is not None:
                close_position(timestamp, exit_price, reason, i)
                pending_exit = False

        equity_values.append(cash + shares * float(bar["close"]))

        # 3) Sinal do fechamento de hoje só pode executar amanhã.
        if position is not None and bool(signals.iloc[i]["exit"]):
            pending_exit = True
            pending_entry = False
        elif position is None and bool(signals.iloc[i]["entry"]):
            pending_entry = True
            pending_exit = False

    # Encerra posição aberta no último fechamento para fechar a contabilidade.
    if position is not None:
        last_date = data.index[-1]
        close_position(last_date, float(data.iloc[-1]["close"]), "Fim do período", len(data) - 1)
        equity_values[-1] = cash

    equity = pd.Series(equity_values, index=data.index, name="equity")
    buy_hold = config.initial_capital * data["close"] / float(data["close"].iloc[0])
    buy_hold.name = "buy_hold"
    trades_df = pd.DataFrame(trades)
    metrics = compute_metrics(
        equity=equity,
        buy_hold=buy_hold,
        trades=trades_df,
        initial_capital=config.initial_capital,
        exposure_days=exposure_days,
        total_days=len(data),
    )
    metrics.update(
        {
            "ticker": ticker,
            "strategy_id": strategy_id,
            "strategy": STRATEGIES[strategy_id]["name"],
            "indicator": STRATEGIES[strategy_id]["indicator"],
            "bars": len(data),
            "start": data.index.min(),
            "end": data.index.max(),
        }
    )
    metrics["score"] = adjusted_score(metrics)
    metrics["low_trades"] = metrics["trades"] < MIN_TRADES_RECOMMENDED

    return {
        "ticker": ticker,
        "strategy_id": strategy_id,
        "strategy": STRATEGIES[strategy_id]["name"],
        "data": data,
        "signals": signals,
        "equity": equity,
        "buy_hold": buy_hold,
        "trades": trades_df,
        "metrics": metrics,
    }


def compute_metrics(
    equity: pd.Series,
    buy_hold: pd.Series,
    trades: pd.DataFrame,
    initial_capital: float,
    exposure_days: int = 0,
    total_days: int | None = None,
) -> dict[str, float | int]:
    """Métricas de performance a partir da curva de capital e dos trades."""

    equity = equity.astype(float)
    daily_returns = equity.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    total_return = (float(equity.iloc[-1]) / initial_capital - 1) * 100
    buy_hold_return = (float(buy_hold.iloc[-1]) / initial_capital - 1) * 100

    running_max = equity.cummax()
    drawdown = equity / running_max - 1
    max_drawdown = float(drawdown.min() * 100) if len(drawdown) else 0.0

    std = float(daily_returns.std(ddof=1)) if len(daily_returns) > 1 else 0.0
    sharpe = (
        float(daily_returns.mean() / std * math.sqrt(TRADING_DAYS)) if std > 0 else 0.0
    )
    downside = np.minimum(daily_returns.to_numpy(dtype=float), 0.0)
    downside_deviation = float(np.sqrt(np.mean(np.square(downside)))) if len(downside) else 0.0
    sortino = (
        float(daily_returns.mean() / downside_deviation * math.sqrt(TRADING_DAYS))
        if downside_deviation > 0
        else 0.0
    )

    if trades is None or trades.empty:
        n_trades = 0
        win_rate = 0.0
        profit_factor = 0.0
        avg_trade_return = 0.0
    else:
        pnl = trades["pnl"].astype(float)
        gross_profit = float(pnl[pnl > 0].sum())
        gross_loss = float(-pnl[pnl < 0].sum())
        if gross_loss > 0:
            profit_factor = gross_profit / gross_loss
        elif gross_profit > 0:
            profit_factor = math.inf
        else:
            profit_factor = 0.0
        n_trades = int(len(trades))
        win_rate = float((pnl > 0).mean() * 100)
        avg_trade_return = float(trades["return_pct"].astype(float).mean())

    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1 / 365.25)
    final_ratio = max(float(equity.iloc[-1]) / initial_capital, 0.0)
    cagr = (final_ratio ** (1 / years) - 1) * 100 if final_ratio > 0 else -100.0
    total = total_days or len(equity)

    return {
        "final_capital": float(equity.iloc[-1]),
        "total_return_pct": float(total_return),
        "buy_hold_return_pct": float(buy_hold_return),
        "alpha_pct": float(total_return - buy_hold_return),
        "cagr_pct": float(cagr),
        "profit_factor": float(profit_factor),
        "win_rate_pct": float(win_rate),
        "max_drawdown_pct": float(max_drawdown),
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "trades": int(n_trades),
        "avg_trade_return_pct": float(avg_trade_return),
        "exposure_pct": float(exposure_days / total * 100) if total else 0.0,
    }


def adjusted_score(metrics: dict[str, Any]) -> float:
    """Score transparente de -100 a +100, penalizando amostra pequena.

    score = 35*tanh(Sharpe/1,5) + 20*tanh(Sortino/2)
          + 25*tanh(ln(Profit Factor)) + 20*tanh(Alpha/50)
          - 30*min(|Max Drawdown|/50, 1)
    Se trades < 15, o score final é multiplicado por 0,5.
    """

    pf = float(metrics.get("profit_factor", 0.0))
    pf_capped = min(max(pf, 0.01), 10.0) if math.isfinite(pf) else 10.0
    score = (
        35 * math.tanh(float(metrics.get("sharpe", 0.0)) / 1.5)
        + 20 * math.tanh(float(metrics.get("sortino", 0.0)) / 2.0)
        + 25 * math.tanh(math.log(pf_capped))
        + 20 * math.tanh(float(metrics.get("alpha_pct", 0.0)) / 50.0)
        - 30 * min(abs(float(metrics.get("max_drawdown_pct", 0.0))) / 50.0, 1.0)
    )
    if int(metrics.get("trades", 0)) < MIN_TRADES_RECOMMENDED:
        score *= 0.5
    return float(score)


def summarize_results(results: list[dict[str, Any]]) -> pd.DataFrame:
    if not results:
        return pd.DataFrame()
    return pd.DataFrame([r["metrics"] for r in results])


def best_by_ticker(summary: pd.DataFrame) -> pd.DataFrame:
    """Estratégia campeã por ativo, preferindo amostras com >= 15 trades."""

    if summary.empty:
        return pd.DataFrame()
    rows: list[pd.Series] = []
    for _ticker, group in summary.groupby("ticker", sort=False):
        eligible = group[group["trades"] >= MIN_TRADES_RECOMMENDED]
        pool = eligible if not eligible.empty else group
        rows.append(pool.sort_values("score", ascending=False).iloc[0])
    best = pd.DataFrame(rows)
    columns = [
        "ticker", "strategy", "indicator", "score", "total_return_pct",
        "alpha_pct", "profit_factor", "win_rate_pct", "max_drawdown_pct",
        "sharpe", "sortino", "trades", "low_trades",
    ]
    return best[columns].sort_values("score", ascending=False).reset_index(drop=True)


def run_matrix(
    data_by_ticker: dict[str, pd.DataFrame],
    strategy_ids: list[str],
    config: BacktestConfig,
) -> tuple[list[dict[str, Any]], list[str]]:
    results: list[dict[str, Any]] = []
    errors: list[str] = []
    for ticker, df in data_by_ticker.items():
        if df is None or df.empty:
            errors.append(f"{ticker}: sem dados; excluído da matriz.")
            continue
        if len(df) < 30:
            errors.append(f"{ticker}: apenas {len(df)} pregões; histórico curto demais.")
        for strategy_id in strategy_ids:
            try:
                results.append(run_backtest(df, ticker, strategy_id, config))
            except Exception as exc:
                errors.append(f"{ticker} × {STRATEGIES[strategy_id]['name']}: {exc}")
    return results, errors


def split_diagnostic(result: dict[str, Any], train_fraction: float = 0.70) -> pd.DataFrame:
    """Diagnóstico cronológico simples: primeiros 70% × últimos 30%.

    Não é otimização walk-forward de parâmetros (eles são fixos); serve para
    verificar se o resultado depende só do trecho inicial.
    """

    equity: pd.Series = result["equity"]
    trades: pd.DataFrame = result["trades"]
    if len(equity) < 10:
        return pd.DataFrame()
    cut = max(1, min(len(equity) - 1, int(len(equity) * train_fraction)))
    segments = [
        ("Primeiros 70%", equity.iloc[:cut]),
        ("Últimos 30%", equity.iloc[cut - 1:]),
    ]
    rows = []
    for label, segment in segments:
        ret = (segment.iloc[-1] / segment.iloc[0] - 1) * 100
        if trades.empty:
            n = 0
        else:
            exits = pd.to_datetime(trades["exit_date"])
            n = int(((exits >= segment.index[0]) & (exits <= segment.index[-1])).sum())
        rows.append(
            {
                "trecho": label,
                "início": segment.index[0].date(),
                "fim": segment.index[-1].date(),
                "retorno_curva_pct": float(ret),
                "trades_encerrados": n,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Interface Streamlit
# ---------------------------------------------------------------------------

METRIC_OPTIONS = {
    "Profit Factor": ("profit_factor", "RdYlGn", 1.0, 0.0, 3.0, ".2f"),
    "Retorno Total (%)": ("total_return_pct", "RdYlGn", 0.0, -100.0, 100.0, ".1f"),
    "Sharpe Ratio": ("sharpe", "RdYlGn", 0.0, -2.0, 2.0, ".2f"),
    "Max Drawdown (%)": ("max_drawdown_pct", "RdYlGn", -20.0, -60.0, 0.0, ".1f"),
}


def _format_number(value: Any, decimals: int = 2, suffix: str = "") -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if math.isinf(number):
        return "∞"
    if math.isnan(number):
        return "—"
    return f"{number:,.{decimals}f}{suffix}".replace(",", "X").replace(".", ",").replace("X", ".")


def _heatmap_figure(summary: pd.DataFrame, metric_label: str):
    column, colorscale, midpoint, zmin, zmax, fmt = METRIC_OPTIONS[metric_label]
    pivot = summary.pivot(index="ticker", columns="strategy", values=column)
    # Mantém a ordem canônica das estratégias no eixo X.
    ordered = [STRATEGIES[s]["name"] for s in STRATEGIES if STRATEGIES[s]["name"] in pivot.columns]
    pivot = pivot.reindex(columns=ordered)

    trades = summary.pivot(index="ticker", columns="strategy", values="trades").reindex_like(pivot)
    win = summary.pivot(index="ticker", columns="strategy", values="win_rate_pct").reindex_like(pivot)
    drawdown = summary.pivot(index="ticker", columns="strategy", values="max_drawdown_pct").reindex_like(pivot)
    custom = np.dstack([trades.to_numpy(), win.to_numpy(), drawdown.to_numpy()])

    z = pivot.to_numpy(dtype=float)
    z_color = np.clip(np.where(np.isinf(z), zmax, z), zmin, zmax)
    text = np.empty(z.shape, dtype=object)
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            value = z[i, j]
            if np.isnan(value):
                text[i, j] = "—"
            elif math.isinf(value):
                text[i, j] = "∞"
            else:
                text[i, j] = format(value, fmt)
            if not np.isnan(trades.iloc[i, j]) and trades.iloc[i, j] < MIN_TRADES_RECOMMENDED:
                text[i, j] = f"{text[i, j]} ⚠"

    fig = go.Figure(
        data=go.Heatmap(
            z=z_color,
            x=list(pivot.columns),
            y=list(pivot.index),
            text=text,
            texttemplate="%{text}",
            customdata=custom,
            colorscale=colorscale,
            zmid=midpoint,
            zmin=zmin,
            zmax=zmax,
            colorbar={"title": metric_label},
            hovertemplate=(
                "<b>%{y}</b> × %{x}<br>"
                f"{metric_label}: %{{text}}<br>"
                "Trades: %{customdata[0]:.0f}<br>"
                "Win rate: %{customdata[1]:.1f}%<br>"
                "Max drawdown: %{customdata[2]:.1f}%<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title=f"Mapa de calor — {metric_label} (⚠ = menos de {MIN_TRADES_RECOMMENDED} trades)",
        xaxis_title="Estratégia",
        yaxis_title="Ticker",
        height=max(420, 90 + 52 * len(pivot.index)),
        margin={"l": 90, "r": 30, "t": 70, "b": 120},
    )
    fig.update_xaxes(tickangle=-25)
    fig.update_yaxes(autorange="reversed")
    return fig


def _equity_figure(result: dict[str, Any]):
    equity: pd.Series = result["equity"]
    buy_hold: pd.Series = result["buy_hold"]
    drawdown = (equity / equity.cummax() - 1) * 100
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=equity.index, y=equity, name="Estratégia", line={"width": 2.5}))
    fig.add_trace(
        go.Scatter(x=buy_hold.index, y=buy_hold, name="Buy & Hold", line={"width": 2, "dash": "dash"})
    )
    fig.add_trace(
        go.Scatter(
            x=drawdown.index,
            y=drawdown,
            name="Drawdown da estratégia (%)",
            yaxis="y2",
            line={"width": 1.5, "color": "rgba(220,53,69,0.75)"},
            fill="tozeroy",
            fillcolor="rgba(220,53,69,0.12)",
        )
    )
    fig.update_layout(
        title=f"{result['ticker']} × {result['strategy']} — curva de capital",
        xaxis_title="Data",
        yaxis_title="Capital",
        yaxis2={"title": "Drawdown (%)", "overlaying": "y", "side": "right", "showgrid": False},
        hovermode="x unified",
        height=520,
        legend={"orientation": "h", "y": 1.08},
    )
    return fig


def _display_summary(summary: pd.DataFrame) -> pd.DataFrame:
    labels = {
        "ticker": "Ticker",
        "strategy": "Estratégia",
        "indicator": "Indicador principal",
        "score": "Score ajustado",
        "total_return_pct": "Retorno (%)",
        "buy_hold_return_pct": "Buy & Hold (%)",
        "alpha_pct": "Alpha (p.p.)",
        "profit_factor": "Profit Factor",
        "win_rate_pct": "Win Rate (%)",
        "max_drawdown_pct": "Max DD (%)",
        "sharpe": "Sharpe",
        "sortino": "Sortino",
        "trades": "Trades",
        "exposure_pct": "Exposição (%)",
        "low_trades": "Amostra pequena",
    }
    cols = [c for c in labels if c in summary.columns]
    return summary[cols].rename(columns=labels)


def main() -> None:
    if st is None:
        raise RuntimeError("Streamlit não instalado. Rode: pip install -r requirements.txt")
    if go is None:
        raise RuntimeError("Plotly não instalado. Rode: pip install -r requirements.txt")

    st.set_page_config(page_title="Backtest Swing Trade 1D", page_icon="📈", layout="wide")
    st.title("📈 Backtest Sistemático — Swing Trade Diário")
    st.caption(
        "Comparação ativo × estratégia sem look-ahead: sinal no fechamento, "
        "execução na abertura do pregão seguinte. Somente posições compradas."
    )

    with st.sidebar:
        st.header("1) Universo e período")
        tickers_raw = st.text_area(
            "Tickers (um por linha ou separados por vírgula)",
            value="PETR4.SA\nVALE3.SA\nITUB4.SA\nWEGE3.SA\nAAPL\nMSFT",
            height=130,
            help="B3: use .SA (ex.: PETR4.SA). Global: AAPL, MSFT etc.",
        )
        auto_suffix = st.checkbox("Adicionar .SA automaticamente a códigos B3", value=True)
        period_label = st.selectbox(
            "Período",
            ["Últimos 3 anos", "Últimos 5 anos", "Últimos 10 anos", "Datas customizadas"],
            index=1,
        )
        today = date.today()
        if period_label == "Datas customizadas":
            start_date = st.date_input("Data inicial", value=today - timedelta(days=5 * 365))
            end_date = st.date_input("Data final", value=today)
        else:
            years = {"Últimos 3 anos": 3, "Últimos 5 anos": 5, "Últimos 10 anos": 10}[period_label]
            end_date = today
            start_date = today - timedelta(days=365 * years)
            st.caption(f"{start_date:%d/%m/%Y} até {end_date:%d/%m/%Y}")
        demo_mode = st.checkbox(
            "Usar dados sintéticos de demonstração",
            value=False,
            help="Para testar a interface sem rede. Não são dados reais de mercado.",
        )

        st.header("2) Estratégias")
        selected_strategies = st.multiselect(
            "Estratégias da matriz",
            options=list(STRATEGIES),
            default=list(STRATEGIES),
            format_func=lambda key: STRATEGIES[key]["name"],
        )

        st.header("3) Capital, custo e risco")
        initial_capital = st.number_input(
            "Capital inicial", min_value=100.0, value=100_000.0, step=1_000.0, format="%.2f"
        )
        cost_pct = st.number_input(
            "Custo operacional por lado (%)",
            min_value=0.0,
            max_value=5.0,
            value=0.10,
            step=0.01,
            format="%.2f",
            help="Corretagem + emolumentos + slippage, aplicado na entrada e na saída.",
        )
        sizing_label = st.radio(
            "Dimensionamento da posição",
            ["Capital total / alocação fixa", "Risco fixo por trade"],
        )
        if sizing_label == "Risco fixo por trade":
            sizing_mode = "risk"
            risk_pct = st.number_input("Risco por trade (% do capital)", 0.1, 10.0, 1.0, 0.1)
            allocation_pct = 100.0
            st.caption("Exige stop loss ativo; a posição é limitada a 100% do capital (sem alavancagem).")
        else:
            sizing_mode = "capital"
            allocation_pct = st.slider("Alocação por posição (% do capital)", 5, 100, 100)
            risk_pct = 1.0

        use_stop = st.checkbox("Usar stop loss", value=True)
        stop_loss_pct = (
            st.number_input("Stop loss (%)", 0.1, 50.0, 8.0, 0.5) if use_stop else None
        )
        use_take = st.checkbox("Usar take profit", value=True)
        take_profit_pct = (
            st.number_input("Take profit (%)", 0.1, 200.0, 16.0, 0.5) if use_take else None
        )
        if not use_stop and not use_take:
            st.info("Saída somente pelo sinal da estratégia (ou fim do período).")
        if sizing_mode == "risk" and not use_stop:
            st.warning("Risco fixo sem stop: será usada alocação de 100% do capital.")

        run_clicked = st.button("▶ Rodar backtest comparativo", type="primary", width="stretch")

    if run_clicked:
        tickers = normalize_tickers(tickers_raw, auto_suffix)
        if not tickers:
            st.error("Informe pelo menos um ticker válido.")
            return
        if not selected_strategies:
            st.error("Selecione pelo menos uma estratégia.")
            return
        if start_date >= end_date:
            st.error("A data inicial deve ser anterior à data final.")
            return

        config = BacktestConfig(
            initial_capital=float(initial_capital),
            cost_pct=float(cost_pct),
            stop_loss_pct=float(stop_loss_pct) if stop_loss_pct is not None else None,
            take_profit_pct=float(take_profit_pct) if take_profit_pct is not None else None,
            sizing_mode=sizing_mode,
            allocation_pct=float(allocation_pct),
            risk_pct=float(risk_pct),
        )
        with st.spinner("Baixando dados e rodando a matriz ativo × estratégia..."):
            if demo_mode:
                data_by_ticker = synthetic_data(tickers, start_date, end_date)
                download_errors = ["Modo demonstração: dados sintéticos, não use para decisão."]
            else:
                data_by_ticker, download_errors = download_data(
                    tuple(tickers), start_date, end_date
                )
            results, run_errors = run_matrix(data_by_ticker, selected_strategies, config)
        st.session_state["results"] = results
        st.session_state["errors"] = download_errors + run_errors
        st.session_state["data_by_ticker"] = data_by_ticker
        st.session_state["config"] = config
        st.session_state["demo_mode"] = demo_mode

    results: list[dict[str, Any]] = st.session_state.get("results", [])
    if not results:
        st.info(
            "Configure tickers, período, estratégias e risco na barra lateral e clique em "
            "**Rodar backtest comparativo**. Para testar sem rede, ative os dados sintéticos."
        )
        with st.expander("Estratégias incluídas e regras resumidas", expanded=True):
            for meta in STRATEGIES.values():
                st.markdown(f"**{meta['name']}** — {meta['description']}")
        return

    errors: list[str] = st.session_state.get("errors", [])
    if errors:
        with st.expander(f"⚠ Avisos de dados/execução ({len(errors)})", expanded=False):
            for error in errors:
                st.write(f"- {error}")
    if st.session_state.get("demo_mode"):
        st.warning("Resultados com dados sintéticos de demonstração — não representam o mercado.")

    summary = summarize_results(results)
    data_by_ticker: dict[str, pd.DataFrame] = st.session_state.get("data_by_ticker", {})
    quality_rows = []
    for ticker, df in data_by_ticker.items():
        quality_rows.append(
            {
                "Ticker": ticker,
                "Pregões": len(df),
                "Início": df.index.min().date() if len(df) else None,
                "Fim": df.index.max().date() if len(df) else None,
                "Status": "OK" if len(df) >= 220 else ("Histórico curto" if len(df) else "Sem dados"),
            }
        )

    tab_overview, tab_detail, tab_method = st.tabs(
        ["🗺️ Visão comparativa", "🔎 Detalhe do par", "🧭 Metodologia"]
    )

    with tab_overview:
        st.subheader("Qualidade dos dados")
        st.dataframe(pd.DataFrame(quality_rows), width="stretch", hide_index=True)

        st.subheader("Mapa de calor: ticker × estratégia")
        metric_label = st.selectbox("Métrica da cor", list(METRIC_OPTIONS), index=0)
        st.plotly_chart(_heatmap_figure(summary, metric_label), width="stretch")
        st.caption(
            "Cores são limitadas para leitura (ex.: Profit Factor acima de 3 satura); "
            "o valor anotado e o hover mostram o número real. ⚠ indica menos de 15 trades."
        )

        st.subheader("Melhores indicadores por papel")
        best = best_by_ticker(summary)
        st.dataframe(
            _display_summary(best),
            width="stretch",
            hide_index=True,
            column_config={
                "Score ajustado": st.column_config.NumberColumn(format="%.1f"),
                "Retorno (%)": st.column_config.NumberColumn(format="%.1f"),
                "Alpha (p.p.)": st.column_config.NumberColumn(format="%.1f"),
                "Profit Factor": st.column_config.NumberColumn(format="%.2f"),
                "Win Rate (%)": st.column_config.NumberColumn(format="%.1f"),
                "Max DD (%)": st.column_config.NumberColumn(format="%.1f"),
                "Sharpe": st.column_config.NumberColumn(format="%.2f"),
                "Sortino": st.column_config.NumberColumn(format="%.2f"),
            },
        )
        st.caption(
            "Campeã pelo score ajustado ao risco, preferindo estratégias com pelo menos "
            "15 trades. Score alto em backtest não é garantia de resultado futuro."
        )

        st.subheader("Matriz completa de métricas")
        st.dataframe(_display_summary(summary), width="stretch", hide_index=True)
        st.download_button(
            "Baixar métricas em CSV",
            data=_display_summary(summary).to_csv(index=False).encode("utf-8"),
            file_name="metricas_backtest_swing.csv",
            mime="text/csv",
        )

    with tab_detail:
        labels = [f"{r['ticker']} × {r['strategy']}" for r in results]
        selected_label = st.selectbox("Selecione o par ativo + estratégia", labels)
        result = results[labels.index(selected_label)]
        metrics = result["metrics"]

        cols = st.columns(6)
        cols[0].metric("Retorno total", _format_number(metrics["total_return_pct"], 1, "%"))
        cols[1].metric("Alpha vs. B&H", _format_number(metrics["alpha_pct"], 1, " p.p."))
        cols[2].metric("Profit Factor", _format_number(metrics["profit_factor"], 2))
        cols[3].metric("Win rate", _format_number(metrics["win_rate_pct"], 1, "%"))
        cols[4].metric("Max drawdown", _format_number(metrics["max_drawdown_pct"], 1, "%"))
        cols[5].metric("Trades", str(metrics["trades"]))
        cols = st.columns(4)
        cols[0].metric("Sharpe", _format_number(metrics["sharpe"], 2))
        cols[1].metric("Sortino", _format_number(metrics["sortino"], 2))
        cols[2].metric("Score ajustado", _format_number(metrics["score"], 1))
        cols[3].metric("Exposição", _format_number(metrics["exposure_pct"], 1, "%"))
        if metrics["low_trades"]:
            st.warning(
                f"Amostra pequena: apenas {metrics['trades']} trades "
                f"(mínimo recomendado: {MIN_TRADES_RECOMMENDED}). Interprete com cautela."
            )

        st.plotly_chart(_equity_figure(result), width="stretch")

        st.subheader("Diagnóstico cronológico 70% × 30%")
        st.dataframe(split_diagnostic(result), width="stretch", hide_index=True)
        st.caption(
            "Parâmetros são fixos e não foram otimizados; este recorte só mostra se o "
            "resultado depende do trecho inicial. Não substitui validação fora da amostra."
        )

        st.subheader("Trades executados")
        trades: pd.DataFrame = result["trades"]
        if trades.empty:
            st.info("Nenhum trade executado neste par no período.")
        else:
            display = trades.copy()
            display["entry_date"] = pd.to_datetime(display["entry_date"]).dt.date
            display["exit_date"] = pd.to_datetime(display["exit_date"]).dt.date
            display = display.rename(
                columns={
                    "entry_date": "Entrada",
                    "entry_price": "Preço entrada",
                    "exit_date": "Saída",
                    "exit_price": "Preço saída",
                    "shares": "Quantidade",
                    "invested": "Investido",
                    "proceeds": "Valor saída",
                    "pnl": "P&L líquido",
                    "return_pct": "Retorno (%)",
                    "bars_held": "Pregões",
                    "exit_reason": "Motivo da saída",
                }
            ).drop(columns=["ticker", "strategy_id", "strategy"], errors="ignore")
            st.dataframe(display, width="stretch", hide_index=True)
            st.download_button(
                "Baixar trades em CSV",
                data=display.to_csv(index=False).encode("utf-8"),
                file_name=f"trades_{result['ticker']}_{result['strategy_id']}.csv",
                mime="text/csv",
            )

    with tab_method:
        st.markdown(
            """
### Premissas e anti-look-ahead
- **Sinal no fechamento, execução na abertura seguinte.** Nenhuma estratégia usa
  máxima/mínima futura; extremos de Donchian/IFR usam apenas pregões anteriores.
- **Somente comprado, uma posição por vez por ativo**, sem alavancagem e com
  quantidade fracionária para não distorcer ativos de preços muito diferentes.
- **Stop/take intrabar conservadores:** gap sai na abertura; se stop e take forem
  tocados no mesmo candle, o stop vence. Como os dados são diários, a ordem real
  intrabar é desconhecida.
- **Custos** são aplicados na entrada e na saída. Impostos específicos, aluguel,
  dividendos em caixa e spread variável não são modelados separadamente; inclua
  uma estimativa no custo/slippage.
- **Buy & Hold** é a variação do preço ajustado no mesmo período, sem custos.
  Alpha é retorno da estratégia menos Buy & Hold, em pontos percentuais.
- **Sharpe/Sortino** usam retornos diários da curva de capital, anualizados por
  √252, com taxa livre de risco igual a zero.
- **Score ajustado** combina Sharpe, Sortino, Profit Factor, Alpha e drawdown
  pela fórmula declarada no código (`adjusted_score`) e penaliza amostras com
  menos de 15 trades pela metade.
- Parâmetros são clássicos e fixos. Escolher a campeã depois de ver a matriz
  ainda gera **viés de seleção**; valide em período posterior/paper antes de operar.
            """
        )
        st.subheader("Regras das estratégias")
        for meta in STRATEGIES.values():
            st.markdown(f"**{meta['name']}** ({meta['indicator']}) — {meta['description']}")


if __name__ == "__main__":
    main()
