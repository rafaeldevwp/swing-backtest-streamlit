# Backtest Sistemático — Swing Trade Diário

Aplicação em **Python + Streamlit** para comparar estratégias clássicas de
swing trade em timeframe diário (1D), em ações da B3 e do mercado global.

Ela gera uma matriz **ativo × estratégia**, mapa de calor interativo em Plotly,
tabela de melhores indicadores por papel, curva de capital contra Buy & Hold e
a lista completa de trades do par selecionado.

## Instalação e execução

Requer Python 3.10 ou superior.

```bash
cd swing-backtest-streamlit
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Depois, abra o endereço mostrado no terminal (normalmente
`http://localhost:8501`).

## Relatório no GitHub Actions + Pages (sem servidor)

O GitHub Pages só serve site estático e o GitHub não roda servidor Streamlit.
Para rodar **dentro do GitHub**, o workflow
`.github/workflows/backtest-report.yml` executa `generate_report.py` nos
servidores do GitHub Actions (manual, em **Actions → Backtest report →
Run workflow**, e automático em dias úteis às 19:30 de Brasília), gera
`docs/index.html` + `docs/results.csv` com a mesma lógica do `app.py`
(10 papéis padrão B3 + global, 5 anos, 7 estratégias) e commita o resultado
se mudou.

Para publicar: **Settings → Pages → Deploy from a branch → `main` → `/docs`**.
O relatório fica em `https://<usuario>.github.io/swing-backtest-streamlit/`,
com mapa de calor, campeã por papel, curvas de capital, tabela completa de
métricas e alerta de amostra pequena (< 15 trades). Não é o app interativo —
é o relatório regenerado a cada execução; para explorar parâmetros, rode o
Streamlit localmente ou conecte o repositório ao Streamlit Community Cloud.

Gerar o mesmo relatório localmente:

```bash
python generate_report.py            # baixa dados reais e escreve em docs/
python generate_report.py --synthetic  # sem rede, só para testar o HTML
```

## O que dá para configurar

- **Tickers editáveis**: B3 com `.SA` (ex.: `PETR4.SA`, `VALE3.SA`) e globais
  (ex.: `AAPL`, `MSFT`). Códigos B3 sem sufixo podem receber `.SA`
  automaticamente.
- **Período**: últimos 3, 5 ou 10 anos, ou datas customizadas.
- **Capital inicial**, custo operacional por lado (corretagem + emolumentos +
  slippage), alocação fixa ou risco fixo por trade.
- **Stop loss % e take profit %** opcionais; sem eles, a saída é só pelo sinal
  da estratégia (ou fim do período).
- **Modo demonstração** com dados sintéticos, para testar a interface sem rede.
  Esses dados são identificados na tela e não representam o mercado.

## Estratégias incluídas

| Estratégia | Regra resumida |
|---|---|
| IFR(2) Reversão | Compra com IFR(2) < 10 e preço > EMA(200); sai acima da máxima dos 2 dias anteriores ou IFR(2) > 70 |
| Cruzamento EMA 9/21 | Compra no cruzamento altista; sai no baixista |
| Bollinger 20/2 | Compra abaixo da banda inferior; sai na média central |
| Donchian 20/10 | Compra acima da máxima de 20 dias; sai abaixo da mínima de 10 dias |
| MACD + EMA(200) | Compra no cruzamento altista do MACD com preço > EMA(200); sai no cruzamento baixista |
| Estocástico lento 14/3/3 | Compra ao sair da sobrevenda (cruza 20); sai ao cruzar 80 para baixo |
| Squeeze Bollinger/Keltner | Compra na expansão após compressão nos 5 pregões anteriores, acima da EMA(20) e da máxima dos 5 dias anteriores; sai abaixo da EMA(20) |

## Métricas e visualizações

Para cada par ativo × estratégia:

- retorno total, Buy & Hold e alpha em pontos percentuais;
- Profit Factor, win rate, max drawdown, Sharpe, Sortino, CAGR, exposição e
  número de trades, com alerta visual para amostras com menos de 15 trades;
- **heatmap Plotly** ticker × estratégia, alternando Profit Factor, Retorno
  Total, Sharpe e Max Drawdown;
- **melhores indicadores por papel**, com estratégia campeã, indicador
  principal e score ajustado ao risco;
- ao selecionar um par: curva de capital × Buy & Hold, drawdown, diagnóstico
  cronológico 70% × 30% e tabela de trades exportável em CSV.

O score ajustado é declarado no código (`adjusted_score`): combina Sharpe,
Sortino, Profit Factor, alpha e drawdown, e é penalizado pela metade quando há
menos de 15 trades. A campeã por papel prefere estratégias com pelo menos 15
trades.

## Premissas importantes

- **Sem look-ahead**: sinais são calculados no fechamento e executados na
  **abertura do pregão seguinte**.
- Somente posições **compradas**, uma por vez em cada ativo, sem alavancagem e
  com quantidade fracionária.
- Stop/take são verificados intrabar de forma conservadora: gap sai na
  abertura e, se stop e take forem tocados no mesmo candle, o stop vence.
- Custo é aplicado na entrada e na saída. Impostos específicos, spread
  variável e dividendos em caixa não são modelados separadamente.
- Dados vêm do `yfinance` com `@st.cache_data` (cache de 1 hora), preços
  ajustados por proventos/desdobramentos quando a fonte fornece.
- Parâmetros são clássicos e fixos: não há otimização no período. Mesmo assim,
  escolher a campeã depois de ver a matriz gera viés de seleção; valide fora da
  amostra/paper antes de operar capital real.

## Testes

Os testes da lógica usam dados sintéticos e não dependem de rede:

```bash
python -m unittest discover -s tests -v
```

Eles cobrem normalização de tickers/dados, sinais das estratégias, execução na
abertura seguinte, stop antes do take, gap de stop, custos, métricas, score e
seleção da campeã por papel.

## Estrutura

```text
swing-backtest-streamlit/
├── app.py              # UI Streamlit + indicadores + estratégias + motor + métricas
├── generate_report.py  # relatório estático (GitHub Actions → docs/)
├── docs/               # index.html + results.csv publicados no GitHub Pages
├── .github/workflows/backtest-report.yml
├── requirements.txt
├── README.md
└── tests/
    ├── test_app.py
    └── test_generate_report.py
```
