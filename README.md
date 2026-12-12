# Quantachain Backend

AI-powered crypto intelligence platform — FastAPI + MongoDB backend for the Quantachain
final-year project (COMSATS University Islamabad). It unifies live market data, on-chain whale
tracking, GPT-based sentiment and geopolitical analysis, price forecasting, fraud detection and
trading behind one API, with an admin control plane on top.

## Modules

| # | Module | Status | Highlights |
|---|--------|--------|------------|
| 1 | Authentication & Access Control | ✅ | Email/password + Google/GitHub OAuth 2.0, JWT access/refresh rotation with reuse detection, TOTP MFA (Google Authenticator) with recovery codes, role-based access (admin / user), API keys, tamper-evident hash-chained audit trail |
| 2 | Multi-Source Data Aggregation | ✅ | Binance WebSocket ticks → MongoDB time-series, 1m candles rolled up to 5m/15m/1h/4h/1d, REST back-fill, CoinGecko + Fear & Greed overview, NewsAPI/RSS/Reddit ingestion with canonical-URL and content dedup, Data Ingestion Hub status |
| 3 | On-Chain Intelligence Engine | ✅ | Whale transfer detection (ETH + ERC-20), exchange flow labelling (inflow/outflow/internal/wallet-to-wallet), smart-money scoring, D3-compatible wallet cluster graphs, netflow analysis, deep wallet/tx investigation, Alchemy → Infura → public RPC failover, Moralis webhook stream integration |
| 4 | Sentiment & Geopolitical Analysis | ✅ | GPT-4o scoring + NER with heuristic fallback, sentiment snapshots ("Vibe Index" 0-100), historical sentiment time-series, Pearson sentiment/price correlation, geopolitical impact heatmap & event categorization |
| 5 | AI Prediction & Forecasting | ✅ | LSTM (TensorFlow, optional) / statistical ensemble, volatility regimes, confidence-scored PDF reports, automated trade signals |
| 6 | Risk Assessment & Fraud Detection | ✅ | Solidity vulnerability scanner (SWC rules) & EVM bytecode analysis, rug-pull / pump-and-dump detection from DEX liquidity, Transparency & Liquidity Score (0-100), FCM & WebSocket alerts, AML blacklist & DEX pair watcher |
| 7 | Admin Dashboard & Monitoring | ✅ | CPU/RAM/event-loop metrics, health dashboard, job scheduler controls, AI model pause/override, user management, audit export, error e-mail alerts |
| 8 | Interactive Research Portal | ✅ | Aligned multi-metric chart series, multi-turn AI research assistant with tool calling (works without an API key), monthly/quarterly macro insights |
| 9 | Trading & Order Execution | ✅ | Paper trading engine (market/limit/stop-loss with FIFO/WAC accounting), wallet-funded live trading (custodial multi-chain wallets, no exchange API keys), real-time portfolio PnL, positions & trade history |
| — | Custodial Wallet | ✅ | Per-user, per-network wallets (EVM chains + TRON), BIP44 deposit addresses derived from a master seed, on-chain deposit detection, idempotent ledger, admin-reviewed withdrawals with on-chain signing |

Cross-cutting: in-app + FCM push notifications, WebSocket streams (`/ws/market`, `/ws/onchain`,
`/ws/alerts`, `/ws/portfolio`, `/ws/ingestion`), persisted job scheduler, structured logging,
per-provider usage metrics. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design and
module contract.

## Quick start

Requirements: Python 3.11+ and a MongoDB 7 (Docker, local install, or a free Atlas cluster).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
copy .env.example .env                 # cp on macOS/Linux; set MONGODB_URI and SECRET_KEY
```

Start MongoDB (pick one):

```bash
docker compose up -d mongo             # local container on :27017
# or set MONGODB_URI to an Atlas connection string in .env
```

Run the API with the background workers in-process (simplest for development):

```bash
RUN_WORKERS_IN_API=true uvicorn app.main:app --reload
# PowerShell:  $env:RUN_WORKERS_IN_API="true"; uvicorn app.main:app --reload
```

Or run them separately (recommended for anything beyond local development):

```bash
uvicorn app.main:app --reload          # API
python -m app.worker                   # ingestion, AI batches, forecasts, scans
```

- Swagger UI: http://127.0.0.1:8000/docs · ReDoc: http://127.0.0.1:8000/redoc
- Health: http://127.0.0.1:8000/api/v1/health

Seed demo data (synthetic candles, sample news, an admin account) so every screen has content
without any API keys:

```bash
python -m scripts.seed_demo            # admin@quantachain.local / Admin1234!
python -m scripts.create_admin --email you@example.com --password 'Str0ngPass!'
```

In development the first registered user is automatically promoted to admin
(`FIRST_ADMIN_EMAIL` does the same in production).

## Configuration

Everything is read from environment variables / `.env` — see [.env.example](.env.example) for the
full, commented list. Every third-party key is optional; features degrade gracefully:

| Provider | Used for | Without it |
|----------|----------|------------|
| Binance / CoinGecko (public) | prices, candles, market overview | — (no key needed) |
| `NEWSAPI_KEY` | global headlines | RSS feeds only |
| `OPENAI_API_KEY` | GPT-4o sentiment, NER, research assistant, narratives | heuristic analyzer + rule-based assistant |
| `ALCHEMY_API_KEY` / `INFURA_API_KEY` | primary EVM RPC with failover | public RPC endpoints |
| `MORALIS_API_KEY` | wallet/token enrichment, streams | block scanning only |
| `ETHERSCAN_API_KEY` | verified contract source | bytecode-only scanning |
| `FCM_SERVICE_ACCOUNT_JSON` | mobile push | in-app + WebSocket alerts |
| `SMTP_*` | admin e-mail alerts | in-app admin notifications |
| TensorFlow (`requirements-ml.txt`) | LSTM forecaster | statistical ensemble |

| `ETHERSCAN_API_KEY` | EVM deposit detection | wallet runs, but deposits are not auto-credited |
| `WALLET_MASTER_MNEMONIC` / `WALLET_MASTER_SEED_HEX` | custodial wallet address derivation | wallet module disabled |
| `TRON_API_KEY` | TRON deposit detection rate limits | public TronGrid (lower limits) |

Live (wallet-funded) trading is off by default (`LIVE_TRADING_ENABLED=false`); paper trading is always
available. Enable the wallet with `WALLET_ENABLED=true` and a master seed, then set
`LIVE_TRADING_ENABLED=true` to trade against real wallet balances. **The master seed controls all user
funds — back it up, keep it out of git, and never change it once users have deposited.**

Deposits are detected per network (EVM via `ETHERSCAN_API_KEY`, TRON via TronGrid) and credited after the
network's confirmation threshold. Withdrawals are reviewed by an admin, then signed and broadcast
automatically on **both EVM and TRON**. For production, configure hot wallets
(`WALLET_EVM_HOT_WALLET_PRIVATE_KEY` / `WALLET_TRON_HOT_WALLET_PRIVATE_KEY`) and enable
`WALLET_AUTO_SWEEP=true` so user deposit balances are consolidated off the derived addresses and
withdrawals are paid from the hot wallet. Because deposit addresses hold no native gas, a built-in
**gas-station** (`WALLET_GAS_TOPUP_ENABLED`) has the hot wallet top up an address that holds tokens,
then sweeps it on the next cycle — so the hot wallet must be funded with native gas.

## Security

Wallet keys are live money. Read [docs/SECURITY.md](docs/SECURITY.md) for the secret inventory,
custody/threat model, production hardening (KMS/HSM, a separate signing service) and incident
response. Generate the master seed and hot-wallet keys — printed to the terminal only, never written
to disk — with:

```bash
python -m scripts.gen_wallet_seed --seed-hex --hot-wallets   # or: make wallet-seed
```

## API overview

All routes are under `/api/v1` and documented in Swagger. Authenticate with
`Authorization: Bearer <access token>` or `X-API-Key: qc_...`.

| Area | Endpoints (abridged) |
|------|----------------------|
| Auth | `POST /auth/register`, `/auth/login`, `/auth/mfa/verify`, `/auth/refresh`, `/auth/logout`, `GET/PATCH/DELETE /auth/me`, `POST /auth/password/forgot`, `POST /auth/password/reset`, `/auth/mfa/*`, `/auth/oauth/{google,github}/start`, `/auth/api-keys`, `/auth/sessions`, `/auth/audit` |
| Market | `GET /market/overview`, `/market/assets?tab=hot|gainers|losers|volume|new`, `/market/assets/{symbol}`, `/market/assets/{symbol}/candles?interval=1h`, `/market/assets/{symbol}/indicators`, `/market/assets/{symbol}/depth`, `/market/news`, `/market/social`, admin `/market/ingestion` |
| On-Chain | `GET /onchain/transfers`, `/onchain/transfers/{tx_hash}`, `/onchain/wallets/{address}`, `/onchain/wallets/{address}/graph`, `/onchain/clusters`, `/onchain/netflow/{symbol}`, `/onchain/investigate`, `POST /onchain/webhooks/moralis` |
| Sentiment | `GET /sentiment/overview`, `/sentiment/history`, `/sentiment/heatmap`, `/sentiment/events`, `/sentiment/correlation`, `POST /sentiment/analyze` |
| Prediction | `GET /predictions` (cross-timeframe matrix), `/predictions/{symbol}` (horizons, path, volatility, signals, model info), `/predictions/{symbol}/history`, `/predictions/{symbol}/volatility`, `/predictions/signals`, `/predictions/accuracy`, `POST /predictions/{symbol}/report` (PDF), admin `/predictions/weights`, `/predictions/models`, `/predictions/refresh` |
| Fraud & Risk | `POST /fraud/scan`, `GET /fraud/scans/{id}`, `/fraud/scans/address/{chain}/{address}`, `/fraud/project-scores/{chain}/{address}`, `GET/POST /fraud/alerts`, `POST /fraud/alerts/{id}/acknowledge`, `GET/POST/DELETE /fraud/watched-pairs`, `GET/POST/DELETE /fraud/blacklist`, `GET /fraud/blacklist/check/{address}`, `/fraud/stats` |
| Research | `GET /research/charts/{symbol}?metrics=price,sentiment,netflow`, `GET /research/export/{symbol}?format=csv|json`, `POST /research/chat/sessions/{id}/messages`, `/research/chat/quick`, `/research/library`, `/research/insights` |
| Trading | `GET/POST /trading/orders`, `DELETE /trading/orders/{id}`, `GET /trading/portfolio`, `GET /trading/positions`, `GET /trading/trades`, `POST /trading/paper/reset` |
| Wallet | `GET /wallets`, `/wallets/summary`, `/wallets/networks`, `/wallets/{chain}/address`, `/wallets/transactions`, `GET/POST /wallets/withdrawals`, `DELETE /wallets/withdrawals/{id}`, admin `/wallets/admin/withdrawals(/decision, /mark-sent)` |
| Admin | `GET /admin/overview`, `/admin/health`, `/admin/system/metrics`, `/admin/jobs`, `/admin/models`, `/admin/users`, `/admin/audit-logs(/export)`, `/admin/logs/export`, `POST /admin/alerts/test` |
| Notifications | `GET /notifications`, `POST /notifications/devices` (FCM token) |
| Health | `GET /health`, `/health/ready` (Kubernetes/Docker probe), `/health/live`, `/health/detailed` |

Errors always have the shape `{"error": {"code", "message", "details", "request_id"}}`.

## Evaluator & Verification CLI Tools

The project includes purpose-built command-line verification and benchmarking suites conforming to SRS Section 2.9 (Evaluation Requirements):

```bash
# 1. System & Service Health Verification Diagnostic
python -m scripts.health_check           # validates DB ping, collections, event bus, and forecasters
python -m scripts.health_check --json    # machine-readable health audit output

# 2. Formal Model & Baseline Evaluation Suite (SRS Table 2.39 & Table 2.40)
python -m scripts.evaluate_models        # compares Rolling Vol, EWMA, GARCH(1,1) & Ensemble (RMSE, MAE, QLIKE)
                                         # benchmarks Heuristic NLP vs Statistical Classifier (F1, Accuracy, CM)
                                         # backtests Buy & Hold vs SMA Crossover vs RSI Mean Reversion
                                         # writes reports to .var/evaluations/

# 3. Paper Trading Strategy Simulator (Module 9 Backtesting)
python -m scripts.backtest --symbol BTCUSDT --strategy sma_crossover
python -m scripts.backtest --symbol ETHUSDT --strategy rsi_momentum --days 30
```

## Development

```bash
ruff check . && ruff format --check .   # lint (100% compliant)
pytest -q                                # run full test suite (123 passed in ~35s)
```

Tests in `.tests/` run against MongoDB (time-series collections included) and never touch the external network; provider clients degrade gracefully or are mocked. Ignored directories (`.docs/`, `.tests/`, `.var/`, `.venv/`) start with a dot and are excluded from git and host deployments.

## Deployment

```bash
docker compose up -d --build           # mongo + api + worker
docker compose --profile tools up -d   # adds mongo-express on :8081
```

The image (`Dockerfile`) runs as a non-root user with a health check; the worker uses the same
image with `python -m app.worker`. Generated files (ML models, PDF reports) live in `DATA_DIR`
(`/app/.var` in the container).

## Project layout

```
app/
  main.py              FastAPI factory + lifespan      app/worker.py   background worker entrypoint
  core/                settings, logging, security, events, metrics, rate limiting
  db/                  Mongo client, Document/Repository base, collections & indexes
  api/                 dependencies (auth/RBAC), router aggregation, health, WebSockets
  integrations/        Binance, CoinGecko, NewsAPI/RSS/Reddit, EVM RPC, Moralis, Etherscan,
                       DexScreener, OpenAI, FCM, SMTP
  workers/             scheduler, ingestion source tracker, runtime
  modules/<module>/    models · repository · schemas · service · router · jobs · tests
scripts/               seed_demo, create_admin
docs/ARCHITECTURE.md   design, module contract, data contracts
```

`.docs/` holds private project documents (the scope document, notes) and is git-ignored.
