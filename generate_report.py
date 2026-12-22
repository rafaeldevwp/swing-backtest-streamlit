"""
Gera o relatório estático de backtest publicado no GitHub Pages.

Reutiliza a lógica quantitativa de ``app.py`` (estratégias, motor sem
look-ahead e métricas) sem abrir a interface Streamlit. É este script que o
GitHub Actions executa em dias úteis; a saída vai para ``docs/index.html`` e
``docs/results.csv``.

Uso local:
    python generate_report.py
    python generate_report.py --tickers PETR4.SA,VALE3.SA,AAPL --years 3
    python generate_report.py --synthetic   # sem rede, só para testar o HTML

Falha de download de um ticker (ou de todos) não quebra a geração: o erro é
registrado no relatório e o processo termina com código 0, para o workflow
publicar o que conseguiu calcular em vez de falhar silenciosamente.
"""

from __future__ import annotations

import argparse
import html
import math
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from app import (
    MIN_TRADES_RECOMMENDED,
    STRATEGIES,
    BacktestConfig,
    best_by_ticker,
    normalize_download,
    normalize_tickers,
    run_matrix,
    summarize_results,
    synthetic_data,
)

DEFAULT_TICKERS = [
    "PETR4.SA",
    "VALE3.SA",
    "ITUB4.SA",
    "WEGE3.SA",
    "BBAS3.SA",
    "ABEV3.SA",
    "AAPL",
    "MSFT",
    "NVDA",
    "AMZN",
]

CSV_COLUMNS = [
    "ticker",
    "strategy",
    "indicator",
    "score",
    "total_return_pct",
    "buy_hold_return_pct",
    "alpha_pct",
    "profit_factor",
    "win_rate_pct",
    "max_drawdown_pct",
    "sharpe",
    "sortino",
    "cagr_pct",
    "trades",
    "low_trades",
    "exposure_pct",
    "final_capital",
    "bars",
    "start",
    "end",
]


# ---------------------------------------------------------------------------
# Download (sem Streamlit: mesmo yfinance, sem cache da UI)
# ---------------------------------------------------------------------------

def download_daily(
    tickers: list[str], start: date, end: date
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Baixa OHLCV diário ajustado; erros por ticker viram avisos, não exceção."""

    errors: list[str] = []
    try:
        import yfinance as yf
    except ImportError:
        return {}, ["Pacote yfinance não instalado. Rode: pip install -r requirements.txt"]

    session = None
    try:
        from curl_cffi import requests as curl_requests

        session = curl_requests.Session(impersonate="chrome")
    except Exception:
        session = None

    end_exclusive = end + timedelta(days=1)
    data: dict[str, pd.DataFrame] = {}
    try:
        raw = yf.download(
            tickers,
            start=start.isoformat(),
            end=end_exclusive.isoformat(),
            interval="1d",
            auto_adjust=True,
            actions=False,
            group_by="ticker",
            threads=False,
            progress=False,
            timeout=30,
            session=session,
        )
        data = normalize_download(raw, tickers)
    except Exception as exc:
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
                timeout=30,
                session=session,
            )
            one = normalize_download(raw_one, [ticker]).get(ticker, pd.DataFrame())
            if one.empty:
                errors.append(
                    f"{ticker}: nenhum dado retornado (rede/timeout, ticker inválido "
                    "ou sem histórico no período)."
                )
            data[ticker] = one
        except Exception as exc:
            data[ticker] = pd.DataFrame()
            errors.append(f"{ticker}: falha no download ({exc}).")

    return data, errors


# ---------------------------------------------------------------------------
# Formatação pt-BR
# ---------------------------------------------------------------------------

def fmt(value: object, decimals: int = 2, suffix: str = "") -> str:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "—"
    if math.isinf(number):
        return "∞"
    if math.isnan(number):
        return "—"
    text = f"{number:,.{decimals}f}"
    text = text.replace(",", "X").replace(".", ",").replace("X", ".")
    return f"{text}{suffix}"


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def _cell(value: object, decimals: int = 2, suffix: str = "", signed: bool = False) -> str:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "<td>—</td>"
    cls = ""
    if signed and math.isfinite(number):
        cls = ' class="pos"' if number > 0 else (' class="neg"' if number < 0 else "")
    return f"<td{cls}>{fmt(number, decimals, suffix)}</td>"


# ---------------------------------------------------------------------------
# Tabelas HTML
# ---------------------------------------------------------------------------

def champions_table(best: pd.DataFrame) -> str:
    if best.empty:
        return "<p>Sem resultados para montar a tabela de campeãs.</p>"
    rows = []
    for _, r in best.iterrows():
        warn = " ⚠" if bool(r["low_trades"]) else ""
        rows.append(
            "<tr>"
            f"<td class='left'><strong>{esc(r['ticker'])}</strong></td>"
            f"<td class='left'>{esc(r['strategy'])}</td>"
            f"<td class='left'>{esc(r['indicator'])}</td>"
            + _cell(r["score"], 1, signed=True)
            + _cell(r["total_return_pct"], 1, "%", signed=True)
            + _cell(r["alpha_pct"], 1, " p.p.", signed=True)
            + _cell(r["profit_factor"], 2)
            + _cell(r["win_rate_pct"], 0, "%")
            + _cell(r["max_drawdown_pct"], 1, "%", signed=True)
            + _cell(r["sharpe"], 2, signed=True)
            + f"<td>{int(r['trades'])}{warn}</td>"
            "</tr>"
        )
    return (
        "<div class='scroll'><table><thead><tr>"
        "<th class='left'>Papel</th><th class='left'>Estratégia campeã</th>"
        "<th class='left'>Indicador principal</th><th>Score</th><th>Retorno</th>"
        "<th>Alpha vs B&amp;H</th><th>Profit Factor</th><th>Win rate</th>"
        "<th>Max drawdown</th><th>Sharpe</th><th>Trades</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )


def full_table(summary: pd.DataFrame) -> str:
    if summary.empty:
        return "<p>Sem resultados.</p>"
    ordered = summary.sort_values(["ticker", "score"], ascending=[True, False])
    rows = []
    for _, r in ordered.iterrows():
        warn = " ⚠" if bool(r["low_trades"]) else ""
        rows.append(
            "<tr>"
            f"<td class='left'><strong>{esc(r['ticker'])}</strong></td>"
            f"<td class='left'>{esc(r['strategy'])}</td>"
            + _cell(r["score"], 1, signed=True)
            + _cell(r["total_return_pct"], 1, "%", signed=True)
            + _cell(r["buy_hold_return_pct"], 1, "%", signed=True)
            + _cell(r["alpha_pct"], 1, " p.p.", signed=True)
            + _cell(r["profit_factor"], 2)
            + _cell(r["win_rate_pct"], 0, "%")
            + _cell(r["max_drawdown_pct"], 1, "%", signed=True)
            + _cell(r["sharpe"], 2, signed=True)
            + _cell(r["sortino"], 2, signed=True)
            + f"<td>{int(r['trades'])}{warn}</td>"
            + _cell(r["exposure_pct"], 0, "%")
            + "</tr>"
        )
    return (
        "<div class='scroll'><table><thead><tr>"
        "<th class='left'>Papel</th><th class='left'>Estratégia</th><th>Score</th>"
        "<th>Retorno</th><th>Buy &amp; Hold</th><th>Alpha</th><th>Profit Factor</th>"
        "<th>Win rate</th><th>Max DD</th><th>Sharpe</th><th>Sortino</th>"
        "<th>Trades</th><th>Exposição</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )


# ---------------------------------------------------------------------------
# Gráficos Plotly (JS via CDN, uma única vez)
# ---------------------------------------------------------------------------

def plotly_blocks(
    summary: pd.DataFrame,
    results: list[dict],
    best: pd.DataFrame,
) -> tuple[str, str]:
    """Retorna (heatmaps_html, curvas_html); vazio se Plotly indisponível."""

    try:
        import plotly.graph_objects as go

        from app import METRIC_OPTIONS, _equity_figure, _heatmap_figure
    except Exception:
        return "", ""
    if summary.empty:
        return "", ""

    heatmaps: list[str] = []
    first = True
    for metric_label in METRIC_OPTIONS:
        fig = _heatmap_figure(summary, metric_label)
        heatmaps.append(
            fig.to_html(
                full_html=False,
                include_plotlyjs="cdn" if first else False,
                config={"responsive": True, "displaylogo": False},
            )
        )
        first = False

    # Curva de capital da campeã de cada papel, reamostrada semanalmente
    # para o HTML não ficar pesado; métricas usam a série diária completa.
    by_key = {(r["ticker"], r["strategy"]): r for r in results}
    curves: list[str] = []
    for _, champ in best.iterrows():
        result = by_key.get((champ["ticker"], champ["strategy"]))
        if result is None:
            continue
        weekly = dict(result)
        weekly["equity"] = result["equity"].resample("W-FRI").last().dropna()
        weekly["buy_hold"] = result["buy_hold"].resample("W-FRI").last().dropna()
        fig = _equity_figure(weekly)
        curves.append(
            fig.to_html(
                full_html=False,
                include_plotlyjs=False,
                config={"responsive": True, "displaylogo": False},
            )
        )
    _ = go  # importado para validar disponibilidade
    return "\n".join(heatmaps), "\n".join(curves)


# ---------------------------------------------------------------------------
# Montagem do relatório
# ---------------------------------------------------------------------------

CSS = """
:root{color-scheme:light}
*{box-sizing:border-box}
body{font-family:system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;margin:0;
 background:#f6f7f9;color:#1a1d21;line-height:1.5}
main{max-width:1180px;margin:0 auto;padding:24px 16px 48px}
h1{font-size:1.6rem;margin:0 0 4px}
h2{font-size:1.2rem;margin:36px 0 8px;border-bottom:2px solid #d9dee6;padding-bottom:6px}
.sub{color:#5a6472;margin:0 0 16px}
.card{background:#fff;border:1px solid #d9dee6;border-radius:12px;padding:16px 20px;margin:16px 0}
.warn{background:#fff8e1;border-color:#e6c65c}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:.9rem;white-space:nowrap}
th,td{padding:7px 10px;text-align:right;border-bottom:1px solid #e6eaf0}
th{background:#eef1f6}
td.left,th.left{text-align:left}
.pos{color:#137333;font-weight:600}
.neg{color:#b3261e;font-weight:600}
ul{margin:8px 0;padding-left:20px}
footer{color:#5a6472;font-size:.85rem;margin-top:40px}
a{color:#0b57d0}
"""


def build_html(
    summary: pd.DataFrame,
    best: pd.DataFrame,
    results: list[dict],
    errors: list[str],
    *,
    generated_at: datetime,
    start: date,
    end: date,
    tickers: list[str],
    config: BacktestConfig,
    synthetic: bool,
) -> str:
    heatmaps, curves = plotly_blocks(summary, results, best)
    errors_html = ""
    if errors:
        items = "".join(f"<li>{esc(e)}</li>" for e in errors)
        errors_html = (
            "<div class='card warn'><strong>Avisos de dados</strong>"
            f"<ul>{items}</ul></div>"
        )
    synthetic_html = (
        "<div class='card warn'><strong>Dados sintéticos de demonstração</strong> — "
        "este relatório foi gerado sem rede e não representa o mercado.</div>"
        if synthetic
        else ""
    )
    stop = "sem stop" if config.stop_loss_pct is None else f"stop {fmt(config.stop_loss_pct, 1, '%')}"
    take = "sem take" if config.take_profit_pct is None else f"take {fmt(config.take_profit_pct, 1, '%')}"
    strategies_items = "".join(
        f"<li><strong>{esc(s['name'])}</strong> ({esc(s['indicator'])}): {esc(s['description'])}</li>"
        for s in STRATEGIES.values()
    )
    return f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Backtest Swing Trade Diário — relatório</title>
<style>{CSS}</style>
</head>
<body>
<main>
<h1>Backtest Sistemático — Swing Trade Diário (1D)</h1>
<p class="sub">Gerado em {generated_at.strftime('%d/%m/%Y às %H:%M')} (America/Sao_Paulo)
pelo GitHub Actions · período {start.strftime('%d/%m/%Y')} a {end.strftime('%d/%m/%Y')} ·
{len(tickers)} papéis × {len(STRATEGIES)} estratégias · capital inicial
R$ {fmt(config.initial_capital, 0)} · custo {fmt(config.cost_pct, 2, '%')} por lado ·
{stop} · {take}</p>
{synthetic_html}
{errors_html}
<div class="card">
<strong>Como ler:</strong> ⚠ marca amostra pequena (menos de {MIN_TRADES_RECOMMENDED}
trades) — trate o número como fraco. O score combina Sharpe, Sortino, Profit
Factor, alpha e drawdown, e é cortado pela metade quando há menos de
{MIN_TRADES_RECOMMENDED} trades. Escolher a campeã depois de ver a matriz gera
viés de seleção: backtest não é prova de vantagem. Dados completos em
<a href="results.csv">results.csv</a>.
</div>

<h2>Melhores indicadores por papel</h2>
{champions_table(best)}

<h2>Mapa de calor — papel × estratégia</h2>
{heatmaps if heatmaps else '<p>Gráficos indisponíveis nesta geração; veja a tabela completa abaixo.</p>'}

<h2>Curvas de capital das campeãs (semanal)</h2>
{curves if curves else '<p>Curvas indisponíveis nesta geração.</p>'}

<h2>Tabela completa de métricas</h2>
{full_table(summary)}

<h2>Estratégias testadas</h2>
<div class="card"><ul>{strategies_items}</ul></div>

<h2>Premissas</h2>
<div class="card"><ul>
<li>Sem look-ahead: sinal no fechamento, execução na <strong>abertura do pregão seguinte</strong>.</li>
<li>Somente posições compradas, uma por vez em cada papel, sem alavancagem.</li>
<li>Stop/take intrabar conservadores: gap sai na abertura; se os dois tocarem no mesmo candle, o stop vence.</li>
<li>Custo operacional aplicado na entrada e na saída; impostos e spread variável não modelados.</li>
<li>Preços diários ajustados via yfinance; parâmetros clássicos e fixos, sem otimização no período.</li>
<li>Valide em paper/fora da amostra antes de operar capital real.</li>
</ul></div>

<footer>Relatório estático gerado por <code>generate_report.py</code> a partir da
mesma lógica do app Streamlit (<code>app.py</code>). Atualização automática em
dias úteis via GitHub Actions.</footer>
</main>
</body>
</html>
"""


def write_outputs(
    output_dir: Path,
    summary: pd.DataFrame,
    best: pd.DataFrame,
    results: list[dict],
    errors: list[str],
    **kwargs,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    index_path = output_dir / "index.html"
    csv_path = output_dir / "results.csv"
    index_path.write_text(
        build_html(summary, best, results, errors, **kwargs), encoding="utf-8"
    )
    if summary.empty:
        pd.DataFrame(columns=CSV_COLUMNS).to_csv(csv_path, index=False)
    else:
        cols = [c for c in CSV_COLUMNS if c in summary.columns]
        summary[cols].to_csv(csv_path, index=False)
    return index_path, csv_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tickers",
        default=",".join(DEFAULT_TICKERS),
        help="Tickers separados por vírgula (padrão: B3 + global).",
    )
    parser.add_argument("--years", type=int, default=5, help="Anos de histórico (padrão: 5).")
    parser.add_argument("--capital", type=float, default=100_000.0)
    parser.add_argument("--cost-pct", type=float, default=0.10, help="Custo %% por lado.")
    parser.add_argument("--stop-pct", type=float, default=8.0)
    parser.add_argument("--take-pct", type=float, default=16.0)
    parser.add_argument("--output-dir", type=Path, default=Path("docs"))
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Usa dados sintéticos (sem rede), só para testar a geração.",
    )
    args = parser.parse_args(argv)

    tickers = normalize_tickers(args.tickers)
    if not tickers:
        print("Nenhum ticker válido informado.", file=sys.stderr)
        return 2
    end = datetime.now(ZoneInfo("America/Sao_Paulo")).date()
    start = end - timedelta(days=365 * args.years)
    config = BacktestConfig(
        initial_capital=args.capital,
        cost_pct=args.cost_pct,
        stop_loss_pct=args.stop_pct if args.stop_pct > 0 else None,
        take_profit_pct=args.take_pct if args.take_pct > 0 else None,
    )
    config.validate()

    if args.synthetic:
        data, errors = synthetic_data(tickers, start, end), []
    else:
        data, errors = download_daily(tickers, start, end)

    results, matrix_errors = run_matrix(data, list(STRATEGIES), config)
    # "sem dados; excluído" já foi avisado no download; não duplicar.
    errors.extend(e for e in matrix_errors if "sem dados; excluído" not in e)
    summary = summarize_results(results)
    best = best_by_ticker(summary)

    index_path, csv_path = write_outputs(
        args.output_dir,
        summary,
        best,
        results,
        errors,
        generated_at=datetime.now(ZoneInfo("America/Sao_Paulo")),
        start=start,
        end=end,
        tickers=tickers,
        config=config,
        synthetic=args.synthetic,
    )
    ok = sum(1 for df in data.values() if df is not None and not df.empty)
    print(
        f"Relatório gerado: {index_path} + {csv_path} "
        f"({ok}/{len(tickers)} papéis com dados, {len(results)} pares calculados, "
        f"{len(errors)} aviso(s))."
    )
    for error in errors:
        print(f"  aviso: {error}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
