# Latency-Aware Limit Order Book Project — AI Context

This file is the self-contained project brief for an AI assistant, teammate, or reviewer. It explains the project's purpose, architecture, dashboard, data, models, simulator, setup, results, terminology, and limitations. Use it as the primary project summary; consult the source code and README for implementation details that change over time.

## 1. Project at a glance

**Project name:** LOB Lab — Latency-Aware Short-Term Price Movement Research Prototype  
**Goal:** Explore whether limit order book (LOB) state and recent price/book signals can help classify short-horizon price movement, and how prediction latency and execution assumptions affect simulated outcomes.  
**Mode:** Offline historical research and browser demonstration. It is not a live trading system, a financial recommendation, or a production-grade execution simulator.  
**Main implementation:** HTML/CSS/JavaScript dashboard plus a local Python/Flask API, Nasdaq legacy ITCH parser, scikit-learn/XGBoost/PyTorch model experiments, and offline execution replay.

### Short spoken project summary

> This is an offline prototype for short-term price-movement research. It reconstructs order books from a Nasdaq historical message sample, derives 18 features, compares Logistic Regression, XGBoost, and GRU against an imbalance baseline, and evaluates predictions with chronological splits. A queue-aware simulator estimates latency and execution costs, but its assumptions make it research-only.

## 2. Problem and motivation

An order book records resting buy and sell interest at different prices. Its imbalance, spread, depth, and changes can contain information about short-term price movement. A model prediction is not useful by itself: inference takes time, and an order may arrive after the book has changed. Therefore the project examines both:

1. **Prediction:** classify a future mid-price change as UP, DOWN, or STABLE.
2. **Execution sensitivity:** replay a hypothetical delayed order against later historical book events, including estimated queue position, fees, partial fills, and exit costs.

The project compares a simple imbalance rule with standard machine-learning baselines and a recurrent neural model. The intended research question is not “which model has the biggest accuracy number?” but how the models compare across class-sensitive metrics, inference latency, and an explicitly assumption-dependent execution simulation.

## 3. End-to-end architecture

The intended pipeline and implemented flow are:

1. **Market events:** either generated in-browser events, a user-uploaded generic event CSV, or the Nasdaq legacy ITCH sample consumed by the local Python backend.
2. **Book reconstruction:** replay order additions, cancels, executions, deletes, and replacements; aggregate remaining quantities by price; maintain best bid/ask and up to five levels per side.
3. **Features and labels:** derive 18 causal book/price features from present and past snapshots. Build labels from the following five valid snapshots.
4. **Chronological experiment:** assign train/validation/test partitions by raw source-message position, purge boundary-crossing target windows, and fit feature scaling on training rows only.
5. **Models:** compare an imbalance rule, multinomial Logistic Regression, XGBoost multiclass trees, and a GRU sequence classifier.
6. **Prediction interface:** record timestamp, predicted class, confidence, and measured model inference latency.
7. **Offline execution replay:** apply model predictions after modeled inference and routing delays; estimate queue consumption, fills, fees, and exits.
8. **Evaluation/dashboard:** show metrics, latency, replayed P&L, book examples, progress, and explicit simulator assumptions.

### Component responsibilities and interfaces

- **Part 1 / market data and LOB:** accepts source events and owns reconstructed timestamped snapshots. A snapshot contains timestamp, bid levels, ask levels, mid-price, spread, quantities, and imbalance.
- **Part 2 / features, labels, splits:** turns snapshots into feature rows and future labels. Only historical/present information is used as input; the label uses a forward horizon.
- **Part 3 / models and inference:** emits a class prediction and confidence. The local historical run also measures p95 inference time on the host running it.
- **Part 4 / prediction record and simulator:** consumes prediction timestamps/classes and latency; the simulator converts them to delayed hypothetical orders and performance records.
- **Dashboard:** visualizes the browser demonstration and the separate local historical experiment. It does not submit orders to an exchange.

## 4. Dashboard: what the website shows and what it means

The dashboard is `index.html`, `styles.css`, and `app.js`. It is a dark, responsive research workspace named **LOB LAB**. It has two separate data paths; do not confuse their outputs.

### A. Browser demonstration

The browser demo generates a deterministic synthetic feed by default (seed 295, 900 generated underlying snapshots). It reconstructs its synthetic order events in JavaScript, fits its own browser Logistic Regression, compares it with an imbalance rule, and runs an illustrative backtest. The user can regenerate the synthetic seed or upload a generic CSV.

The browser CSV input expects headers `timestamp,type,order_id,side,price,size`. Supported actions include ADD, UPDATE, CANCEL, and TRADE, with documented aliases in `README.md`. Input is processed in the browser, limited to 5 MB / 50,000 rows, and requires at least 80 valid snapshots. This is a generic CSV interface, not a venue adapter.

### B. Nasdaq ITCH benchmark panel

The **Nasdaq ITCH benchmark** panel calls the local API. The user chooses MSFT or CSCO and clicks **Run 6.1M-message experiment**. The panel reports ingest/training progress, source-message and symbol snapshot counts, split sizes, model metrics, local inference p95, queue-replay statistics, sample book levels, and assumptions.

The historical panel displays the actual Nasdaq experiment output. The synthetic browser KPIs, synthetic price chart, synthetic book snapshot, and two-row browser model table remain a separate demonstration; they do not automatically become the Nasdaq dataset's charts. The historical benchmark panel has its own four-model table and a separate example book.

Changing the execution-delay control updates the browser demo and is sent as the routing-delay setting when a new Nasdaq experiment is started. To see the historical result under a different delay, rerun the historical experiment.

### Dashboard controls and output meanings

- **Load event CSV:** replaces browser synthetic input with local CSV events.
- **Execution delay:** chooses modeled routing delay in event/tick units (0, 1, 2, 4, or 6). It is not a measured network round trip.
- **Regenerate:** increments the synthetic-data seed and clears CSV selection.
- **Test accuracy:** fraction of held-out labels classified correctly.
- **Macro F1:** mean F1 over DOWN, STABLE, and UP; helps expose performance hidden by class imbalance.
- **Inference p95:** 95th-percentile local prediction runtime. It is hardware/software dependent and is not end-to-end exchange latency.
- **Simulated net P&L (bps):** sum of modeled per-trade net returns in basis points after assumed costs. It is not realized investment profit or a dollar return.
- **Prediction record:** example timestamp, predicted class, confidence, actual class, and imbalance.
- **Price timeline / selected snapshot:** browser demonstration visualization, not a live feed. In historical mode the Nasdaq panel separately shows a book example.
- **Progress status:** local API job progress while it reads/replays the archive and trains the models.

## 5. Dataset and exchange-adapter scope

### Dataset identity

- **Publisher/source:** Nasdaq-hosted historical archive, `S010303-v2.zip`.
- **Archive URL:** https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/S010303-v2.zip
- **Session date:** 2003-01-03.
- **Protocol:** legacy Nasdaq ITCH 1.x fixed-width ASCII sample. This is **not ITCH 5.0** and is not a general adapter for modern Nasdaq feeds.
- **Contents:** one `S010303-v2.txt` message file; 6,115,982 physical lines, consisting of 6,115,981 valid messages plus one trailing blank line.
- **SHA-256 of archive:** `EB67A239CF09B7DE1843F6B0EDE3C473616CC5CAC777B293BBE15608BF51794D`.
- **Price scale:** integer price field multiplied by 0.0001 USD.
- **Timestamp scale:** milliseconds since midnight.
- **Observed message counts:** A (Add) 2,921,796; X (Cancel) 2,762,898; E (Execute) 257,338; P (Trade) 173,947; S (System) 2.

The parser replays all messages to maintain order state and creates valid snapshots for the chosen symbol. The measured MSFT run found 166,809 symbol messages and reconstructed 166,805 valid two-sided snapshots. CSCO is an available dashboard choice; exact row counts depend on the selected symbol.

The adapter understands the sample's fixed-width message layouts, including Add, Cancel, Execute, Delete, Replace, Trade, and System handling. It checks row widths, timestamp order, quantities, and book depth, and fails explicitly on unsupported or malformed records. Do not describe this as a universal Nasdaq/ITCH parser.

### Dataset availability and redistribution

The raw archive exists locally at `data/raw/nasdaq_itch1_20030103.zip`, but is deliberately excluded from the public Git repository because its redistribution/license terms have not been independently verified. Each teammate should obtain the archive from Nasdaq with:

```powershell
python download_dataset.py
```

The downloader verifies the SHA-256 and ZIP integrity before saving the file. The source archive is a dependency for the full historical benchmark; a GitHub clone alone does not include it.

## 6. Features, labels, and data partitioning

The Python historical pipeline computes these 18 features in this order:

1. Top-five-level book imbalance.
2. Best bid/ask spread in ticks.
3. Five-snapshot momentum in basis points.
4. Micro-edge: imbalance multiplied by relative spread.
5–8. Mid-price returns over 1, 5, 10, and 20 snapshots, in basis points.
9–10. Rolling return volatility over 5 and 20 observations.
11–12. Total displayed bid and ask quantity across the top five levels.
13. Depth imbalance.
14. Relative spread in basis points.
15. Change in imbalance from the previous snapshot.
16. Change in spread, in ticks.
17. Microprice offset from mid-price, in basis points.
18. Signed change in bid/ask depth (signed depth flow).

At snapshot *t*, the target is the mid-price return from *t* to *t+5*. Label is UP if the return exceeds +1.1 bps, DOWN if it is below −1.1 bps, and STABLE otherwise.

Partitions are chronological 70% train, 15% validation, 15% test using original feed message positions rather than random shuffling. Rows are purged if their five-snapshot forward label would cross a train/validation boundary. StandardScaler parameters are fit only using training rows. The GRU input sequence consists of the current snapshot and the previous 19 snapshots (20 total), with the matching five-snapshot-ahead label.

## 7. Models and training

- **Imbalance rule:** hand-coded threshold baseline based on book imbalance and short-horizon momentum.
- **Logistic Regression:** scikit-learn multinomial classifier with balanced class weights, standardized inputs, 500 maximum iterations, and fixed random seed.
- **XGBoost:** three-class `multi:softprob` gradient-boosted trees; histogram tree method, 120 estimators maximum, depth 5, learning rate 0.08, validation-based early stopping.
- **GRU:** PyTorch gated recurrent unit network with a 32-unit hidden state and three output classes; Adam learning rate 0.001, class-weighted cross entropy, gradient clipping, 3 epochs by default, full training set up to 500,000 rows by default. `LOB_GRU_EPOCHS` and `LOB_GRU_MAX_ROWS` can change local compute.

GRU is implemented; an LSTM model is not implemented. Do not claim that the project benchmarks LSTM.

## 8. Offline execution simulator and limitations

For each non-STABLE signal in the held-out test period, the research simulator:

1. Delays order arrival by measured p95 inference time plus the configured routing-delay snapshots.
2. Submits a hypothetical 100-share passive limit at the relevant touch.
3. Starts with visible top-level quantity ahead in queue.
4. Credits 50% of later cancellations at that price against queue ahead; observed executions must consume remaining queue ahead before they can fill the hypothetical order.
5. Expires an unfilled order after 100 selected-symbol snapshots; permits partial entry.
6. Exits five snapshots after first fill, walking up to five visible book levels and allowing partial exit.
7. Subtracts assumed 0.2 bps maker fee, 1.5 bps taker fee, and a simple visible-depth impact adjustment.
8. Skips overlapping signals while a simulated position is open.

These are explicit approximations, not true counterfactual fills. The historical feed cannot tell us our hypothetical order's actual queue priority. The simulator does not model exchange acknowledgements, venue routing, hidden liquidity, realistic market impact, inventory/capital constraints, current fee schedules, or production hardware/network behavior. P&L can be very negative and is sensitive to assumptions. Always describe it as an offline research simulator, not production-grade execution.

## 9. Recorded example results

Saved example artifacts under `data/processed/` are for MSFT from the 2003-01-03 archive and a three-epoch CPU GRU run. The data has a strong class imbalance: 147,551 STABLE labels versus 9,569 DOWN and 9,661 UP. This explains why accuracy alone is misleading.

| Model | Test accuracy | Test macro F1 | Example simulated net P&L |
|---|---:|---:|---:|
| Imbalance rule | 33.5% | 22.9% | −359.0 bps |
| Logistic Regression | 52.1% | 33.4% | −494.7 bps |
| XGBoost | 88.9% | 32.1% | −27.6 bps |
| GRU | 58.4% | 36.1% | −430.6 bps |

These are example results from the saved run, not promised outcomes. Inference latency varies by host and run. XGBoost's 88.9% accuracy should not be read as strong directional prediction: it predicts STABLE for most test rows and has only 32.1% macro F1. The recorded simulated P&L is negative for every model. The prototype does not establish a profitable strategy.

The split for this MSFT result has 116,621 training rows, 25,590 validation rows, and 24,560 test rows (10 purged boundary rows). Current result JSON and model artifacts are written by a run and can be regenerated; consult the result JSON for exact run metadata.

## 10. Dashboard and backend setup

### Teammate setup

From the project directory, with Python 3.10+ and PowerShell:

```powershell
python -m pip install -r requirements.txt
python download_dataset.py
python server.py
```

Open http://127.0.0.1:8001. Keep the terminal running while using the historical experiment. Flask on this port serves both the dashboard and API. The page can also be opened as `index.html` for the synthetic demo; the Nasdaq experiment still needs `server.py` running. Do not use the GitHub repository URL as if it were a deployed interactive application.

### API routes

- `GET /` and `GET /index.html`: dashboard.
- `GET /app.js`, `GET /styles.css`: dashboard assets.
- `GET /api/health`: server status, archive availability, message count, and output path.
- `POST /api/run`: start an experiment. JSON fields: `symbol` (defaults to MSFT) and `routing_delay_events` (integer 0–6). Returns a job ID.
- `GET /api/status/<job_id>`: job progress/status/result.

Jobs are held in server memory while running. Completed model/result files are saved in `data/processed/`. The service binds to localhost (`127.0.0.1`), so teammates on other computers cannot use the developer's local API; each teammate runs the project locally. GitHub stores source and saved artifacts, but it does not host this Python service.

### Python dependencies

Declared in `requirements.txt`: Flask, NumPy, scikit-learn, PyTorch, and XGBoost. The browser-only synthetic demo does not need these packages; the local Nasdaq pipeline does.

## 11. Repository files

- `index.html` — dashboard layout and architecture/benchmark panels.
- `styles.css` — dark responsive visual styling.
- `app.js` — deterministic synthetic feed, CSV import, browser Logistic Regression/rule demo, charts, API requests, progress polling, and historical result rendering.
- `server.py` — Flask dashboard/API server and asynchronous experiment-job handling.
- `research_pipeline.py` — Nasdaq ITCH 1.x parser/replay, feature/label creation, chronological splits, model training/evaluation, and queue-aware simulator.
- `download_dataset.py` — Nasdaq archive downloader, SHA-256 verification, and ZIP integrity check.
- `requirements.txt` — Python package dependencies.
- `tests/test_research_pipeline.py` — parser and queue simulator tests.
- `tests/test_server.py` — dashboard assets and health-route test.
- `data/processed/` — example MSFT results, Logistic Regression/XGBoost/GRU model artifacts, and scaler data; regenerated by experiments.
- `data/raw/nasdaq_itch1_20030103.zip` — downloaded locally; ignored by Git and fetched with the downloader.
- `README.md` — setup and implementation overview.
- `PROJECT_CONTEXT.md` — this AI-oriented project knowledge base.

GitHub repository: https://github.com/abhishek-jha-24/LatencyNewRepo  
The project code and saved processed model/result artifacts are committed. The raw Nasdaq archive is intentionally not committed.

## 12. Verification performed

Focused Python unit tests cover valid Add/Execute parsing, malformed record-width rejection, queue-ahead consumption before fill, partial fills, and local dashboard/API serving. JavaScript syntax is checked with `node --check app.js`; Python modules are checked with `python -m py_compile`. The full archive has been replayed and the dashboard's historical experiment has been run through the UI.

## 13. Glossary and likely professor questions

**What is a limit order book?** A record of outstanding limit buy orders (bids) and sell orders (asks), grouped by price and quantity.

**What does LOB mean?** Limit Order Book.

**What is the mid-price?** The average of the best bid and best ask.

**What is spread?** Best ask minus best bid; it is an immediate measure of the gap between buying and selling prices.

**What is order-book imbalance?** A normalized difference between bid and ask depth. Positive values indicate more displayed bid quantity; negative values indicate more displayed ask quantity.

**What is ITCH?** Nasdaq's market-data message protocol for disseminating order-book events. This project uses one old fixed-width ASCII ITCH 1.x sample, not the current binary ITCH 5.0 format.

**Why use a chronological split?** Financial events are time ordered. Random splitting can train on future regimes and test on past ones, creating unrealistic leakage. Purging also avoids labels whose forward horizon crosses a split boundary.

**Why report macro F1 as well as accuracy?** STABLE dominates the labels. A model can have high accuracy by mostly predicting STABLE while performing poorly on UP and DOWN. Macro F1 gives each class equal weight.

**What is GRU?** Gated Recurrent Unit, a recurrent neural network that processes a sequence while using gates to retain or update information. Here it sees 20 consecutive feature snapshots. It is not an LSTM.

**What is inference p95?** The 95th percentile of measured single-example model inference times on the local host. It is a local benchmark, not an exchange round-trip time or guaranteed latency.

**How does the simulator estimate queue position?** It assumes visible touch quantity is ahead, discounts later cancellations by 50%, and counts observed executions only after they consume the estimated queue ahead. This is a model assumption; actual queue position is unknowable for a hypothetical order.

**Is this production-ready or profitable?** No. It is an offline prototype. It is not connected to an exchange, and all saved model example P&Ls are negative. Execution assumptions require stronger validation.

**Can teammates click the GitHub page to run the experiment?** Not directly. GitHub contains the source code and saved artifacts, not a running Python service. Each teammate installs dependencies, downloads the Nasdaq sample, runs `python server.py`, and opens the local URL.

**Why isn't the data archive in GitHub?** Its redistribution terms have not been verified. The downloader fetches it from Nasdaq and checks its SHA-256 instead.

## 14. Separate supplied materials

The original user supplied LOB design/workbook documents and a project abstract as requirements/context for the prototype. The CMPE 253 course plan and ICE Operations Support Analyst interview-preparation documents are separate topics and are not LOB components. Do not claim that the unrelated course or interview materials are implemented in this project.
