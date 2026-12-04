# LOB Lab — latency-aware research prototype

This prototype has two deliberately separate paths:

- **Browser demonstration:** deterministic synthetic order-book data (or a small user-provided event CSV), browser Logistic Regression, and an illustrative backtest.
- **Nasdaq historical experiment:** a local Python API that reads a 6,115,981-message Nasdaq sample, rebuilds a selected symbol's book, trains Logistic Regression/XGBoost/GRU, compares an imbalance-rule baseline, and runs an offline queue-aware replay.

The Nasdaq path is a historical research experiment, not a live trading system, a production execution simulator, or investment advice.

## Run the website and Nasdaq experiment

Use Python 3.10+ and run these from the project directory:

1. Install the dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

2. Download and verify the Nasdaq sample once on each computer:

   ```powershell
   python download_dataset.py
   ```

   The downloader retrieves the official sample and verifies its SHA-256 before saving it under `data/raw/`. The archive is not committed to this repository because its redistribution terms have not been independently verified.

3. Start the website and API together:

   ```powershell
   python server.py
   ```

   Open `http://127.0.0.1:8001`. The same server hosts the website and its research API, so no separate static server is needed.

4. In the **Nasdaq ITCH benchmark** panel, choose MSFT or CSCO and click **Run 6.1M-message experiment**. The page shows ingest/training progress and reports test metrics and replay assumptions when complete.

The browser-only synthetic demonstration also works by opening `index.html` directly. The Nasdaq experiment requires `python server.py` to remain running; it does not transmit the dataset or results to a remote service. Generated model files and experiment results are saved under `data/processed/`.

## Dataset and adapter scope

The `download_dataset.py` script fetches the Nasdaq-hosted `S010303-v2.zip` sample (2003-01-03). Its single ASCII file has 6,115,982 physical lines: **6,115,981 valid messages and one trailing empty line**. The downloader verifies the archive SHA-256; the parser permits only that final empty line, verifies the valid-message count, and checks timestamp order, record widths, order quantities, and reconstructed book depth before training.

Source: [Nasdaq ITCH historical archive](https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/S010303-v2.zip). This is a **legacy ITCH 1.x fixed-width ASCII sample**, not ITCH 5.0 and not a general adapter for current Nasdaq feeds. It supports the message layouts in this sample (Add, Cancel, Execute, Delete, Replace, Trade, and System); unsupported message types fail explicitly. The source archive's redistribution/licensing terms have not been independently verified; check Nasdaq's terms before redistributing the ZIP or generated data.

All source messages are replayed to maintain order state, but model rows are generated from the selected symbol's valid reconstructed snapshots. The selected symbol, split sizes, and available snapshot counts are reported in the results.

## Model and evaluation details

- 18 causal book/price features; labels are DOWN / STABLE / UP from the five-snapshot forward mid-price return using a ±1.1 bps dead band.
- Chronological 70% / 15% / 15% partitions are placed by source-message position. Rows whose five-snapshot label horizon crosses a partition boundary are purged.
- Standardization is fit on training rows only. GRU sequences contain the current snapshot and previous 19 snapshots; its training-only labels align to the same forward horizon.
- Baselines/models: imbalance rule, scaled multinomial Logistic Regression, XGBoost multiclass trees with validation early stopping, and a 32-unit GRU. The GRU defaults to three epochs; `LOB_GRU_EPOCHS` and `LOB_GRU_MAX_ROWS` can reduce local compute for experiments.
- Accuracy and macro F1 are measured on the held-out test period. Inference p95 is measured on the local host and is not comparable across machines.

## Offline execution simulator assumptions

The simulator submits a 100-share passive order at the touch after measured p95 inference and the selected routing delay. It begins with visible top-level size ahead in the queue, credits 50% of subsequent cancellations against that queue, and requires observed executions to consume the remaining queue before simulated fills. Unfilled orders expire after 100 selected-symbol snapshots. Partial entries are allowed; exits occur five snapshots after the first fill and walk up to five visible book levels.

The displayed research P&L subtracts an assumed 0.2 bps maker fee, 1.5 bps taker fee, and a simple visible-depth impact adjustment. This historical sample does not provide our counterfactual order's true queue priority. The cancellation-credit fraction, arrival delay, touch-fill behavior, exit timing, and impact adjustment are modeling assumptions; results are sensitive to them and are not production-grade execution estimates. The simulator does not model exchange acknowledgements, venue routing, hidden liquidity, market impact beyond that simple adjustment, portfolio/inventory limits, or modern fee schedules.

## Browser CSV demonstration

Open `index.html` directly or through the static server. **Load event CSV** accepts `timestamp,type,order_id,side,price,size`, with `ADD`/`UPDATE`/`CANCEL`/`TRADE` actions. CSVs are processed locally in the browser and are limited to 5 MB / 50,000 rows. This generic CSV parser is not an exchange-specific adapter.

The supplied course plan and ICE interview-preparation documents are separate from the LOB requirements and are not represented as system components.
