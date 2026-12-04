"use strict";

const LABELS = [-1, 0, 1];
const LABEL_NAMES = { "-1": "DOWN", "0": "STABLE", "1": "UP" };
const FEATURES = [
  "imbalance", "spread", "momentum", "microEdge", "return1", "return5",
  "return10", "return20", "volatility5", "volatility20", "bidDepth",
  "askDepth", "depthImbalance", "relativeSpread", "imbalanceChange",
  "spreadChange", "micropriceOffset", "signedFlow"
];
const HORIZON = 5;
const SAMPLE_COUNT = 900;

let dataset;
let results;
let seed = 295;
let uploadedDataset = null;

const elements = {
  delay: document.getElementById("delay-select"),
  model: document.getElementById("model-select"),
  regenerate: document.getElementById("regenerate"),
  upload: document.getElementById("upload-trigger"),
  rows: document.getElementById("model-rows"),
  file: document.getElementById("event-file"),
  dataStatus: document.getElementById("data-status"),
  nasdaqRun: document.getElementById("nasdaq-run"),
  nasdaqSymbol: document.getElementById("nasdaq-symbol"),
  nasdaqStatus: document.getElementById("nasdaq-status"),
  nasdaqProgress: document.getElementById("nasdaq-progress"),
  nasdaqResults: document.getElementById("nasdaq-results")
};

function randomGenerator(start) {
  let state = start >>> 0;
  return function random() {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

function gaussian(random) {
  const first = Math.max(random(), 1e-12);
  return Math.sqrt(-2 * Math.log(first)) * Math.cos(2 * Math.PI * random());
}

function makeDataset(currentSeed) {
  const random = randomGenerator(currentSeed);
  const rawSnapshots = [];
  let mid = 100;
  let momentum = 0;
  let regime = 0;
  for (let index = 0; index < SAMPLE_COUNT; index += 1) {
    if (index % 95 === 0) regime = gaussian(random) * 0.000035;
    const imbalance = Math.max(-0.88, Math.min(0.88, 0.58 * (rawSnapshots[index - 1]?.imbalance || 0) + gaussian(random) * 0.38));
    const spread = 1 + Math.floor(random() * 3);
    const noise = gaussian(random) * 0.00025;
    const change = regime + imbalance * 0.000055 + noise;
    const nextMid = mid * (1 + change);
    const bidSize = Math.round(100 + (1 + imbalance) * 220 + random() * 80);
    const askSize = Math.round(100 + (1 - imbalance) * 220 + random() * 80);
    momentum = index > 5 ? (mid / (rawSnapshots[index - 5]?.mid || mid) - 1) * 10000 : 0;
    rawSnapshots.push({
      index,
      timestamp: Date.UTC(2025, 0, 2, 9, 30) + index * 10,
      mid,
      nextMid,
      imbalance,
      spread,
      momentum,
      microEdge: imbalance * spread,
      bidSize,
      askSize
    });
    mid = nextMid;
  }

  const feed = snapshotsToOrderEvents(rawSnapshots);
  return makeTrainingDataset(reconstructBook(feed), feed.length, "synthetic");
}

function snapshotsToOrderEvents(snapshots) {
  const feed = [];
  const activeOrders = new Map();
  for (const snapshot of snapshots) {
    const spreadPrice = snapshot.spread * 0.01;
    for (let level = 0; level < 5; level += 1) {
      const definitions = [
        {
          id: `bid-${level}`,
          side: "BUY",
          price: snapshot.mid - spreadPrice / 2 - level * 0.01,
          size: Math.round(snapshot.bidSize * (0.72 + level * 0.19))
        },
        {
          id: `ask-${level}`,
          side: "SELL",
          price: snapshot.mid + spreadPrice / 2 + level * 0.01,
          size: Math.round(snapshot.askSize * (0.72 + level * 0.19))
        }
      ];
      for (const order of definitions) {
        const previous = activeOrders.get(order.id);
        if (previous) {
          feed.push({ timestamp: snapshot.timestamp, type: "CANCEL", orderId: order.id });
        }
        feed.push({
          timestamp: snapshot.timestamp,
          type: "ADD",
          orderId: order.id,
          side: order.side,
          price: order.price,
          size: order.size
        });
        activeOrders.set(order.id, order);
      }
    }
  }
  return feed;
}

function reconstructBook(feed) {
  const orders = new Map();
  const snapshots = [];
  let initialized = false;
  let cursor = 0;
  while (cursor < feed.length) {
    const timestamp = feed[cursor].timestamp;
    while (cursor < feed.length && feed[cursor].timestamp === timestamp) {
      const event = feed[cursor];
      const type = event.type;
      if (type === "ADD") {
        if (orders.has(event.orderId)) throw new Error(`Duplicate active order id "${event.orderId}".`);
        orders.set(event.orderId, { side: event.side, price: event.price, size: event.size });
      } else if (type === "UPDATE") {
        if (!orders.has(event.orderId)) throw new Error(`Cannot update unknown order "${event.orderId}".`);
        orders.set(event.orderId, { side: event.side, price: event.price, size: event.size });
      } else if (type === "CANCEL") {
        if (!orders.delete(event.orderId)) throw new Error(`Cannot cancel unknown order "${event.orderId}".`);
      } else if (type === "TRADE") {
        const order = orders.get(event.orderId);
        if (!order) throw new Error(`Cannot execute unknown order "${event.orderId}".`);
        if (event.size > order.size) throw new Error(`Trade size exceeds remaining size for "${event.orderId}".`);
        if (event.size === order.size) orders.delete(event.orderId);
        else order.size -= event.size;
      }
      cursor += 1;
    }

    const bidLevels = new Map();
    const askLevels = new Map();
    for (const order of orders.values()) {
      const levels = order.side === "BUY" ? bidLevels : askLevels;
      levels.set(order.price, (levels.get(order.price) || 0) + order.size);
    }
    const bids = [...bidLevels].map(([price, size]) => ({ price, size })).sort((a, b) => b.price - a.price).slice(0, 5);
    const asks = [...askLevels].map(([price, size]) => ({ price, size })).sort((a, b) => a.price - b.price).slice(0, 5);
    if (!bids.length || !asks.length) {
      if (!initialized) continue;
      throw new Error(`Book is one-sided at ${new Date(timestamp).toISOString()}.`);
    }
    const bid = bids[0];
    const ask = asks[0];
    if (bid.price >= ask.price) throw new Error(`Crossed book at ${new Date(timestamp).toISOString()}.`);
    initialized = true;
    const bidDepth = bids.reduce((sum, level) => sum + level.size, 0);
    const askDepth = asks.reduce((sum, level) => sum + level.size, 0);
    snapshots.push({
      index: snapshots.length,
      timestamp,
      bids,
      asks,
      mid: (bid.price + ask.price) / 2,
      spread: ask.price - bid.price,
      bidSize: bid.size,
      askSize: ask.size,
      bidDepth,
      askDepth,
      imbalance: (bidDepth - askDepth) / (bidDepth + askDepth)
    });
  }
  return snapshots;
}

function makeTrainingDataset(events, sourceEventCount, sourceType) {
  const featureLatencies = [];
  for (let index = 0; index < events.length; index += 1) {
    const featureStart = performance.now();
    const event = events[index];
    const previous = events[Math.max(0, index - 1)];
    const returnFor = (period) => {
      const base = events[Math.max(0, index - period)].mid;
      return (event.mid / base - 1) * 10000;
    };
    const returnWindow = (period) => {
      const start = Math.max(1, index - period + 1);
      const returns = [];
      for (let point = start; point <= index; point += 1) {
        returns.push((events[point].mid / events[point - 1].mid - 1) * 10000);
      }
      const mean = returns.reduce((sum, value) => sum + value, 0) / (returns.length || 1);
      return Math.sqrt(returns.reduce((sum, value) => sum + (value - mean) ** 2, 0) / (returns.length || 1));
    };
    event.momentum = returnFor(5);
    event.microEdge = event.imbalance * event.spread / event.mid * 10000;
    const bidDepth = event.bidDepth;
    const askDepth = event.askDepth;
    const bestBid = event.bids[0].price;
    const bestAsk = event.asks[0].price;
    const microprice = (bestAsk * event.bidSize + bestBid * event.askSize) / (event.bidSize + event.askSize);
    event.features = [
      event.imbalance,
      event.spread,
      event.momentum,
      event.microEdge,
      returnFor(1),
      returnFor(5),
      returnFor(10),
      returnFor(20),
      returnWindow(5),
      returnWindow(20),
      bidDepth,
      askDepth,
      (bidDepth - askDepth) / (bidDepth + askDepth),
      event.spread / event.mid * 10000,
      event.imbalance - previous.imbalance,
      event.spread - previous.spread,
      (microprice - event.mid) / event.mid * 10000,
      ((event.bidSize - previous.bidSize) - (event.askSize - previous.askSize)) /
        Math.max(1, event.bidSize + event.askSize)
    ];
    featureLatencies.push(performance.now() - featureStart);
  }

  const allRows = [];
  for (let index = 20; index < events.length - HORIZON; index += 1) {
    const event = events[index];
    const forwardReturn = events[index + HORIZON].mid / event.mid - 1;
    const threshold = 0.00011;
    const label = forwardReturn > threshold ? 1 : forwardReturn < -threshold ? -1 : 0;
    allRows.push({ event, targetIndex: index + HORIZON, features: event.features, label, forwardReturn });
  }

  const trainCutoff = Math.floor(events.length * 0.70);
  const validationCutoff = Math.floor(events.length * 0.85);
  const trainRows = allRows.filter((row) => row.targetIndex < trainCutoff);
  const validationRows = allRows.filter((row) => row.event.index >= trainCutoff && row.targetIndex < validationCutoff);
  const testRows = allRows.filter((row) => row.event.index >= validationCutoff);
  const rows = [...trainRows, ...validationRows, ...testRows];
  return {
    events,
    rows,
    trainRows,
    validationRows,
    testRows,
    trainEnd: trainRows.length,
    validationEnd: trainRows.length + validationRows.length,
    trainCutoff,
    validationCutoff,
    featureLatencyP95: percentile(featureLatencies, 0.95),
    sourceEventCount,
    sourceType
  };
}

function parseCsvLine(line) {
  const cells = [];
  let value = "";
  let quoted = false;
  for (let index = 0; index < line.length; index += 1) {
    const character = line[index];
    if (character === '"') {
      if (quoted && line[index + 1] === '"') {
        value += '"';
        index += 1;
      } else {
        quoted = !quoted;
      }
    } else if (character === "," && !quoted) {
      cells.push(value.trim());
      value = "";
    } else {
      value += character;
    }
  }
  if (quoted) throw new Error("CSV contains an unclosed quoted field.");
  cells.push(value.trim());
  return cells;
}

function parseEventCsv(text) {
  const lines = text.split(/\r?\n/).filter((line) => line.trim());
  if (lines.length < 2) throw new Error("CSV must include a header and event rows.");
  const headers = parseCsvLine(lines[0]).map((header, index) => (index === 0 ? header.replace(/^\uFEFF/, "") : header).toLowerCase());
  const required = ["timestamp", "type", "order_id", "side", "price", "size"];
  const columns = Object.fromEntries(required.map((name) => [name, headers.indexOf(name)]));
  const missing = required.filter((name) => columns[name] < 0);
  if (missing.length) throw new Error(`Missing CSV columns: ${missing.join(", ")}.`);
  if (lines.length - 1 > 50000) throw new Error("CSV exceeds the 50,000-event demo limit.");

  const events = lines.slice(1).map((line, lineIndex) => {
    const cells = parseCsvLine(line);
    const rawTimestamp = cells[columns.timestamp];
    const timestamp = rawTimestamp && Number.isFinite(Number(rawTimestamp))
      ? Number(rawTimestamp)
      : Date.parse(rawTimestamp);
    const type = (cells[columns.type] || "").toUpperCase();
    const orderId = cells[columns.order_id];
    const sideValue = (cells[columns.side] || "").toUpperCase();
    const side = ["B", "BUY", "BID"].includes(sideValue)
      ? "BUY"
      : ["A", "ASK", "S", "SELL"].includes(sideValue) ? "SELL" : "";
    const price = Number(cells[columns.price]);
    const size = Number(cells[columns.size]);
    if (!Number.isFinite(timestamp)) throw new Error(`Invalid timestamp on CSV line ${lineIndex + 2}.`);
    if (!orderId) throw new Error(`Missing order_id on CSV line ${lineIndex + 2}.`);
    if (!["ADD", "NEW", "INSERT", "UPDATE", "MODIFY", "CANCEL", "DELETE", "REMOVE", "TRADE", "EXECUTE"].includes(type)) {
      throw new Error(`Unsupported event type on CSV line ${lineIndex + 2}: "${type}".`);
    }
    const normalizedType = ["NEW", "INSERT"].includes(type) ? "ADD"
      : type === "MODIFY" ? "UPDATE"
      : ["DELETE", "REMOVE"].includes(type) ? "CANCEL"
      : type === "EXECUTE" ? "TRADE" : type;
    if (["ADD", "UPDATE"].includes(normalizedType)) {
      if (!side || !Number.isFinite(price) || price <= 0 || !Number.isFinite(size) || size <= 0) {
        throw new Error(`Invalid side, price, or size on CSV line ${lineIndex + 2}.`);
      }
    }
    if (normalizedType === "TRADE" && (!Number.isFinite(size) || size <= 0)) {
      throw new Error(`Invalid trade size on CSV line ${lineIndex + 2}.`);
    }
    return {
      timestamp,
      type: normalizedType,
      orderId,
      side,
      price,
      size,
      sequence: lineIndex
    };
  });
  events.sort((first, second) => first.timestamp - second.timestamp || first.sequence - second.sequence);
  return events;
}

function fitLogistic(rows) {
  const means = FEATURES.map((_, column) => rows.reduce((sum, row) => sum + row.features[column], 0) / rows.length);
  const scales = FEATURES.map((_, column) => {
    const variance = rows.reduce((sum, row) => sum + (row.features[column] - means[column]) ** 2, 0) / rows.length;
    return Math.sqrt(variance) || 1;
  });
  const weights = LABELS.map(() => Array(FEATURES.length + 1).fill(0));
  const normalized = (row) => [1, ...row.features.map((value, index) => (value - means[index]) / scales[index])];
  const learningRate = 0.045;
  for (let epoch = 0; epoch < 260; epoch += 1) {
    const gradients = LABELS.map(() => Array(FEATURES.length + 1).fill(0));
    for (const row of rows) {
      const vector = normalized(row);
      const probabilities = softmax(weights.map((weight) => dot(weight, vector)));
      LABELS.forEach((label, classIndex) => {
        const error = probabilities[classIndex] - (row.label === label ? 1 : 0);
        vector.forEach((value, featureIndex) => {
          gradients[classIndex][featureIndex] += error * value / rows.length;
        });
      });
    }
    weights.forEach((weight, classIndex) => {
      weight.forEach((_, featureIndex) => {
        const regularizer = featureIndex === 0 ? 0 : weight[featureIndex] * 0.008;
        weight[featureIndex] -= learningRate * (gradients[classIndex][featureIndex] + regularizer);
      });
    });
  }
  return {
    predict(row) {
      const probabilities = softmax(weights.map((weight) => dot(weight, normalized(row))));
      const best = probabilities.indexOf(Math.max(...probabilities));
      return { label: LABELS[best], confidence: probabilities[best] };
    }
  };
}

function softmax(values) {
  const maximum = Math.max(...values);
  const exponents = values.map((value) => Math.exp(value - maximum));
  const total = exponents.reduce((sum, value) => sum + value, 0);
  return exponents.map((value) => value / total);
}

function dot(first, second) {
  return first.reduce((sum, value, index) => sum + value * second[index], 0);
}

function predictRule(row) {
  const score = row.features[0] * 0.8 + row.features[2] * 0.012;
  const label = score > 0.14 ? 1 : score < -0.14 ? -1 : 0;
  const confidence = Math.min(0.94, 0.51 + Math.abs(score) * 0.34);
  return { label, confidence };
}

function percentile(values, fraction) {
  if (!values.length) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.floor((sorted.length - 1) * fraction))];
}

function metrics(predictions) {
  const accuracy = predictions.filter((entry) => entry.prediction.label === entry.row.label).length / predictions.length;
  const classScores = LABELS.map((label) => {
    const truePositive = predictions.filter((entry) => entry.row.label === label && entry.prediction.label === label).length;
    const falsePositive = predictions.filter((entry) => entry.row.label !== label && entry.prediction.label === label).length;
    const falseNegative = predictions.filter((entry) => entry.row.label === label && entry.prediction.label !== label).length;
    const precision = truePositive / (truePositive + falsePositive || 1);
    const recall = truePositive / (truePositive + falseNegative || 1);
    return 2 * precision * recall / (precision + recall || 1);
  });
  return { accuracy, macroF1: classScores.reduce((sum, value) => sum + value, 0) / classScores.length };
}

function runBacktest(predictions, delayTicks, inferenceLatencyMs) {
  let cumulative = 0;
  const curve = [];
  for (const entry of predictions) {
    const direction = entry.prediction.label;
    if (direction !== 0) {
      const eventTime = entry.row.event.timestamp;
      const arrivalTime = eventTime + inferenceLatencyMs;
      let entryIndex = entry.row.event.index + 1;
      while (entryIndex < dataset.events.length && dataset.events[entryIndex].timestamp < arrivalTime) {
        entryIndex += 1;
      }
      entryIndex += delayTicks;
      const exitIndex = entryIndex + HORIZON;
      const events = dataset.events;
      if (exitIndex < events.length) {
        const entryPrice = events[entryIndex].mid;
        const exitPrice = events[exitIndex].mid;
        const grossBps = direction * (exitPrice / entryPrice - 1) * 10000;
        const spreadCostBps = entry.row.event.spread / entryPrice * 10000;
        const slippageBps = 0.18 + delayTicks * 0.09;
        cumulative += grossBps - 1.5 - spreadCostBps - slippageBps;
      }
    }
    curve.push(cumulative);
  }
  return { netPnl: cumulative, curve };
}

function evaluate(name, predict, testRows, delayTicks) {
  const predictions = [];
  const latencies = [];
  for (const row of testRows) {
    const start = performance.now();
    let prediction;
    for (let repetition = 0; repetition < 32; repetition += 1) {
      prediction = predict(row);
    }
    latencies.push(Math.max(0.001, (performance.now() - start) / 32));
    predictions.push({ row, prediction });
  }
  const summary = metrics(predictions);
  const latencyP95 = percentile(latencies, 0.95);
  const backtest = runBacktest(predictions, delayTicks, latencyP95);
  return {
    name,
    predictions,
    accuracy: summary.accuracy,
    macroF1: summary.macroF1,
    latencyP95,
    netPnl: backtest.netPnl,
    curve: backtest.curve
  };
}

function runExperiment() {
  dataset = uploadedDataset || makeDataset(seed);
  const trainingRows = dataset.trainRows;
  const validationRows = dataset.validationRows;
  const testRows = dataset.testRows;
  if (!trainingRows.length || !testRows.length) {
    throw new Error("The dataset is too small to create train and test partitions.");
  }
  const model = fitLogistic(trainingRows);
  const delayTicks = Number(elements.delay.value);
  const validationAccuracy = (predict) => validationRows.filter((row) => predict(row).label === row.label).length / validationRows.length;
  results = {
    logistic: evaluate("Logistic regression", (row) => model.predict(row), testRows, delayTicks),
    rule: evaluate("Imbalance rule", predictRule, testRows, delayTicks)
  };
  results.logistic.validationAccuracy = validationAccuracy((row) => model.predict(row));
  results.rule.validationAccuracy = validationAccuracy(predictRule);
  document.getElementById("seed-label").textContent = dataset.sourceType === "synthetic"
    ? `seed ${seed} · ${dataset.rows.length} labeled events`
    : `${dataset.sourceType} · ${dataset.rows.length} labeled events`;
  document.getElementById("notice-copy").textContent = dataset.sourceType === "synthetic"
    ? "Illustrative results from deterministic synthetic data. Use the Nasdaq ITCH panel for the separate historical-feed experiment; neither is a trading recommendation."
    : "Results use the selected imported event CSV. Validate the feed schema, assumptions, and outputs before interpreting them.";
  document.getElementById("demo-badge").textContent = dataset.sourceType === "synthetic" ? "SYNTHETIC DEMO" : "CSV REPLAY";
  document.getElementById("instrument-symbol").textContent = dataset.sourceType === "synthetic" ? "SYN" : "CSV";
  document.getElementById("instrument-name").textContent = dataset.sourceType === "synthetic" ? "Synthetic asset" : "Imported asset";
  document.getElementById("footer-data-note").textContent = dataset.sourceType === "synthetic"
    ? "Browser charts use generated data · Nasdaq experiment is separate · No live market connection"
    : "Imported CSV processed locally · No live market connection · No investment advice";
  elements.dataStatus.textContent = `${dataset.sourceEventCount.toLocaleString()} events → ${dataset.events.length.toLocaleString()} snapshots → ${dataset.rows.length.toLocaleString()} labeled rows; feature p95 ${dataset.featureLatencyP95.toFixed(3)} ms.`;
  elements.dataStatus.classList.remove("error");
  document.getElementById("architecture-status").innerHTML = `<i></i> ${dataset.sourceType === "synthetic" ? "Synthetic" : "Imported CSV"} pipeline is runnable`;
  render();
}

function render() {
  const selectedModel = elements.model.value;
  const result = results[selectedModel];
  const selectedIndex = Math.floor(result.predictions.length * 0.56);
  const selected = result.predictions[selectedIndex];
  const event = selected.row.event;

  document.getElementById("kpi-accuracy").textContent = formatPercent(result.accuracy);
  document.getElementById("kpi-latency").innerHTML = `${result.latencyP95.toFixed(3)}<small> ms</small>`;
  document.getElementById("latency-breakdown").textContent =
    `Feature p95 ${dataset.featureLatencyP95.toFixed(3)} + inference p95 ${result.latencyP95.toFixed(3)} ms (component estimate)`;
  const pnl = document.getElementById("kpi-pnl");
  pnl.textContent = `${result.netPnl >= 0 ? "+" : ""}${result.netPnl.toFixed(1)} bps`;
  pnl.classList.toggle("positive", result.netPnl >= 0);
  pnl.classList.toggle("negative", result.netPnl < 0);
  document.getElementById("kpi-count").textContent = result.predictions.length.toLocaleString();
  renderTable();
  renderPrediction(selected);
  renderBook(event);
  drawPriceChart(event.index);
  drawEquityChart(result.curve);
}

function renderTable() {
  elements.rows.innerHTML = "";
  ["logistic", "rule"].forEach((key) => {
    const result = results[key];
    const row = document.createElement("tr");
    row.className = key === elements.model.value ? "selected" : "";
    row.dataset.model = key;
    row.innerHTML = `
      <td><span class="model-name"><i class="model-mark ${key === "rule" ? "rule" : ""}"></i>${result.name}</span></td>
      <td>${formatPercent(result.accuracy)}</td>
      <td>${formatPercent(result.validationAccuracy)}</td>
      <td>${formatPercent(result.macroF1)}</td>
      <td>${result.latencyP95.toFixed(3)} ms</td>
      <td class="${result.netPnl >= 0 ? "positive" : "negative"}">${result.netPnl >= 0 ? "+" : ""}${result.netPnl.toFixed(1)} bps</td>`;
    row.addEventListener("click", () => {
      elements.model.value = key;
      render();
    });
    elements.rows.appendChild(row);
  });
}

function renderPrediction(entry) {
  const labelName = LABEL_NAMES[String(entry.prediction.label)];
  const predictionClass = document.getElementById("prediction-class");
  predictionClass.textContent = labelName;
  predictionClass.className = `prediction-class ${labelName.toLowerCase()}`;
  document.getElementById("prediction-confidence").textContent = formatPercent(entry.prediction.confidence);
  document.getElementById("confidence-bar").style.width = `${entry.prediction.confidence * 100}%`;
  document.getElementById("prediction-timestamp").textContent = new Date(entry.row.event.timestamp).toISOString().slice(11, 23) + " UTC";
  document.getElementById("prediction-latency").textContent = `${results[elements.model.value].latencyP95.toFixed(3)} ms p95`;
  const actual = document.getElementById("prediction-actual");
  actual.textContent = LABEL_NAMES[String(entry.row.label)];
  actual.className = entry.row.label === entry.prediction.label ? "positive" : "negative";
  document.getElementById("prediction-imbalance").textContent = entry.row.event.imbalance.toFixed(3);
}

function renderBook(event) {
  const spread = event.spread;
  document.getElementById("snapshot-time").textContent = new Date(event.timestamp).toISOString().slice(11, 23) + " UTC";
  document.getElementById("book-spread").textContent = `spread ${spread.toFixed(2)}`;
  document.getElementById("book-mid").textContent = event.mid.toFixed(4);
  document.getElementById("book-imbalance").textContent = `${event.imbalance >= 0 ? "+" : ""}${event.imbalance.toFixed(3)}`;
  document.getElementById("imbalance-bar").style.left = `${((event.imbalance + 1) / 2) * 100}%`;
  const asks = document.getElementById("asks");
  const bids = document.getElementById("bids");
  asks.replaceChildren();
  bids.replaceChildren();
  document.getElementById("book-depth-label").textContent = `${Math.max(event.asks.length, event.bids.length)} levels · reconstructed book`;
  event.asks.forEach((level) => asks.appendChild(makeBookRow(level.price.toFixed(4), level.size, level.size / 800)));
  event.bids.forEach((level) => bids.appendChild(makeBookRow(level.price.toFixed(4), level.size, level.size / 800)));
}

function makeBookRow(price, size, depth) {
  const row = document.createElement("div");
  row.className = "book-row";
  row.style.setProperty("--depth", `${Math.min(100, depth * 100)}%`);
  const priceCell = document.createElement("span");
  priceCell.textContent = price;
  const sizeCell = document.createElement("span");
  sizeCell.textContent = String(size);
  row.append(priceCell, sizeCell);
  return row;
}

function formatPercent(value) {
  return `${(value * 100).toFixed(1)}%`;
}

function prepareCanvas(canvas) {
  const bounds = canvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.round(bounds.width * ratio));
  canvas.height = Math.max(1, Math.round(bounds.height * ratio));
  const context = canvas.getContext("2d");
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  return { context, width: bounds.width, height: bounds.height };
}

function drawPriceChart(selectedIndex) {
  const canvas = document.getElementById("price-chart");
  const { context: ctx, width, height } = prepareCanvas(canvas);
  ctx.clearRect(0, 0, width, height);
  const padding = { left: 45, right: 10, top: 8, bottom: 12 };
  const points = dataset.events;
  const min = Math.min(...points.map((point) => point.mid));
  const max = Math.max(...points.map((point) => point.mid));
  const x = (index) => padding.left + index / (points.length - 1) * (width - padding.left - padding.right);
  const y = (price) => padding.top + (max - price) / (max - min || 1) * (height - padding.top - padding.bottom);

  ctx.font = '9px "DM Mono", monospace';
  ctx.textAlign = "right";
  for (let tick = 0; tick <= 4; tick += 1) {
    const price = max - (max - min) * tick / 4;
    const lineY = y(price);
    ctx.strokeStyle = "#263341";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padding.left, lineY);
    ctx.lineTo(width - padding.right, lineY);
    ctx.stroke();
    ctx.fillStyle = "#708194";
    ctx.fillText(price.toFixed(2), padding.left - 7, lineY + 3);
  }

  const splitX = [dataset.trainCutoff, dataset.validationCutoff].map(x);
  ctx.setLineDash([3, 5]);
  splitX.forEach((position) => {
    ctx.strokeStyle = "#8b99a65e";
    ctx.beginPath();
    ctx.moveTo(position, padding.top);
    ctx.lineTo(position, height - padding.bottom);
    ctx.stroke();
  });
  ctx.setLineDash([]);

  const gradient = ctx.createLinearGradient(0, padding.top, 0, height - padding.bottom);
  gradient.addColorStop(0, "#70b5ff33");
  gradient.addColorStop(1, "#70b5ff00");
  ctx.beginPath();
  points.forEach((point, index) => {
    const pointX = x(index);
    const pointY = y(point.mid);
    if (index === 0) ctx.moveTo(pointX, pointY);
    else ctx.lineTo(pointX, pointY);
  });
  ctx.lineTo(x(points.length - 1), height - padding.bottom);
  ctx.lineTo(x(0), height - padding.bottom);
  ctx.closePath();
  ctx.fillStyle = gradient;
  ctx.fill();

  ctx.beginPath();
  points.forEach((point, index) => {
    if (index === 0) ctx.moveTo(x(index), y(point.mid));
    else ctx.lineTo(x(index), y(point.mid));
  });
  ctx.strokeStyle = "#70b5ff";
  ctx.lineWidth = 1.7;
  ctx.stroke();
  const selected = points[selectedIndex];
  const selectedX = x(selectedIndex);
  const selectedY = y(selected.mid);
  ctx.strokeStyle = "#f0bb6270";
  ctx.setLineDash([2, 4]);
  ctx.beginPath();
  ctx.moveTo(selectedX, padding.top);
  ctx.lineTo(selectedX, height - padding.bottom);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.beginPath();
  ctx.arc(selectedX, selectedY, 4, 0, Math.PI * 2);
  ctx.fillStyle = "#f0bb62";
  ctx.fill();
  ctx.strokeStyle = "#111923";
  ctx.lineWidth = 2;
  ctx.stroke();
}

function drawEquityChart(values) {
  const canvas = document.getElementById("equity-chart");
  const { context: ctx, width, height } = prepareCanvas(canvas);
  ctx.clearRect(0, 0, width, height);
  if (!values.length) return;
  const padding = { left: 42, right: 10, top: 8, bottom: 9 };
  const min = Math.min(0, ...values);
  const max = Math.max(0, ...values);
  const range = max - min || 1;
  const x = (index) => padding.left + index / Math.max(1, values.length - 1) * (width - padding.left - padding.right);
  const y = (value) => padding.top + (max - value) / range * (height - padding.top - padding.bottom);
  const zeroY = y(0);
  ctx.strokeStyle = "#334252";
  ctx.beginPath();
  ctx.moveTo(padding.left, zeroY);
  ctx.lineTo(width - padding.right, zeroY);
  ctx.stroke();
  ctx.fillStyle = "#748597";
  ctx.font = '9px "DM Mono", monospace';
  ctx.textAlign = "right";
  ctx.fillText(`${max.toFixed(0)}`, padding.left - 6, padding.top + 3);
  ctx.fillText("0", padding.left - 6, zeroY + 3);
  ctx.fillText(`${min.toFixed(0)}`, padding.left - 6, height - padding.bottom);

  const positive = values[values.length - 1] >= 0;
  const color = positive ? "#2bd6a0" : "#fb7185";
  ctx.beginPath();
  values.forEach((value, index) => {
    if (index === 0) ctx.moveTo(x(index), y(value));
    else ctx.lineTo(x(index), y(value));
  });
  ctx.lineTo(x(values.length - 1), zeroY);
  ctx.lineTo(x(0), zeroY);
  ctx.closePath();
  ctx.fillStyle = positive ? "#2bd6a016" : "#fb718516";
  ctx.fill();
  ctx.beginPath();
  values.forEach((value, index) => {
    if (index === 0) ctx.moveTo(x(index), y(value));
    else ctx.lineTo(x(index), y(value));
  });
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.6;
  ctx.stroke();
}

async function runNasdaqExperiment() {
  const api = window.location.protocol === "file:"
    ? "http://127.0.0.1:8001"
    : window.location.origin;
  elements.nasdaqRun.disabled = true;
  elements.nasdaqProgress.hidden = false;
  elements.nasdaqProgress.value = 0;
  elements.nasdaqResults.hidden = true;
  elements.nasdaqStatus.classList.remove("error");
  elements.nasdaqStatus.textContent = "Checking local research API…";
  try {
    const healthResponse = await fetch(`${api}/api/health`);
    const health = await healthResponse.json();
    if (!healthResponse.ok || !health.archive_available) {
      throw new Error(health.error || "Local API is running, but the Nasdaq archive is unavailable.");
    }

    const startResponse = await fetch(`${api}/api/run`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        symbol: elements.nasdaqSymbol.value,
        routing_delay_events: Number(elements.delay.value)
      })
    });
    const started = await startResponse.json();
    if (!startResponse.ok) throw new Error(started.error || "Could not start the Nasdaq experiment.");
    elements.nasdaqStatus.textContent = `Processing ${health.dataset_rows.toLocaleString()} source messages…`;

    while (true) {
      await new Promise((resolve) => window.setTimeout(resolve, 1000));
      const statusResponse = await fetch(`${api}/api/status/${started.job_id}`);
      const job = await statusResponse.json();
      if (!statusResponse.ok) throw new Error(job.error || "Could not read experiment status.");
      elements.nasdaqProgress.value = Math.round(job.progress * 100);
      elements.nasdaqStatus.textContent = `${job.message} · ${Math.round(job.progress * 100)}%`;
      if (job.status === "failed") throw new Error(job.error || "The Nasdaq experiment failed.");
      if (job.status === "completed") {
        renderNasdaqResults(job.result);
        elements.nasdaqStatus.textContent = "Historical replay and model comparison completed.";
        elements.nasdaqProgress.value = 100;
        break;
      }
    }
  } catch (error) {
    elements.nasdaqStatus.textContent = error.message;
    elements.nasdaqStatus.classList.add("error");
  } finally {
    elements.nasdaqRun.disabled = false;
  }
}

function renderNasdaqResults(result) {
  const metadata = result.metadata;
  const summary = document.getElementById("nasdaq-summary");
  const modelRows = document.getElementById("nasdaq-model-rows");
  const number = (value) => Number(value).toLocaleString();
  summary.replaceChildren();
  [
    [`${number(metadata.dataset_rows)} messages`, `${metadata.protocol} · ${metadata.date}`],
    [`${number(metadata.reconstructed_snapshots)} snapshots`, `${metadata.symbol} · ${number(metadata.symbol_messages)} symbol messages`],
    [`${number(metadata.train_rows)} / ${number(metadata.validation_rows)} / ${number(metadata.test_rows)}`, "Train / validation / test rows · chronological"],
    [`${metadata.feature_count} causal features`, `Label horizon ${metadata.label_horizon_snapshots} snapshots · threshold ${metadata.label_threshold_bps} bps`]
  ].forEach(([heading, detail]) => {
    const item = document.createElement("div");
    const strong = document.createElement("strong");
    const span = document.createElement("span");
    strong.textContent = heading;
    span.textContent = detail;
    item.append(strong, span);
    summary.appendChild(item);
  });

  modelRows.replaceChildren();
  ["logistic", "xgboost", "gru", "rule"].forEach((key) => {
    const model = result.models[key];
    const simulation = model.simulation;
    const row = document.createElement("tr");
    const pnlClass = model.net_pnl_bps >= 0 ? "positive" : "negative";
    row.innerHTML = `
      <td><span class="model-name">${model.name}</span></td>
      <td>${(model.test.accuracy * 100).toFixed(1)}%</td>
      <td>${(model.test.macro_f1 * 100).toFixed(1)}%</td>
      <td>${model.latency_p95_ms.toFixed(3)} ms</td>
      <td class="${pnlClass}">${model.net_pnl_bps >= 0 ? "+" : ""}${model.net_pnl_bps.toFixed(1)} bps</td>
      <td>${number(simulation.filled_trades)} / ${number(simulation.signals_submitted)}</td>`;
    modelRows.appendChild(row);
  });

  const assumptions = result.models.logistic.simulation;
  document.getElementById("nasdaq-simulation-note").textContent =
    `Offline queue model: ${assumptions.maker_fee_bps} bps maker + ${assumptions.taker_fee_bps} bps taker fees; ${Math.round(assumptions.queue_cancel_credit * 100)}% of cancellations credited ahead of the simulated order; ${assumptions.queue_timeout_events} symbol-snapshot queue timeout; ${metadata.execution_delay_events} routing-delay snapshots plus measured p95 inference. Partial fills and exits walking the visible five-level book are counted. Research assumptions only—not production execution.`;

  const book = result.example_book;
  const bidText = book.bids.slice(0, 3).map((level) => `${level.price.toFixed(4)} × ${level.size}`).join(" · ");
  const askText = book.asks.slice(0, 3).map((level) => `${level.price.toFixed(4)} × ${level.size}`).join(" · ");
  document.getElementById("nasdaq-book-example").innerHTML =
    `<strong>${metadata.symbol} book sample · ${book.timestamp}</strong> &nbsp; ` +
    `Bids: ${bidText} &nbsp;|&nbsp; Asks: ${askText} &nbsp;|&nbsp; ` +
    `Mid ${book.mid.toFixed(4)} · Spread ${book.spread.toFixed(4)} · Imbalance ${book.imbalance.toFixed(3)}`;
  elements.nasdaqResults.hidden = false;
}

elements.delay.addEventListener("change", runExperiment);
elements.model.addEventListener("change", render);
elements.upload.addEventListener("click", () => elements.file.click());
elements.nasdaqRun.addEventListener("click", runNasdaqExperiment);
elements.file.addEventListener("change", async () => {
  const file = elements.file.files[0];
  if (!file) return;
  try {
    if (file.size > 5 * 1024 * 1024) throw new Error("CSV exceeds the 5 MB demo limit.");
    const feed = parseEventCsv(await file.text());
    const snapshots = reconstructBook(feed);
    if (snapshots.length < 80) throw new Error(`Need at least 80 timestamped snapshots; found ${snapshots.length}.`);
    const nextDataset = makeTrainingDataset(snapshots, feed.length, `CSV: ${file.name}`);
    if (!nextDataset.rows.length) throw new Error("No labeled rows could be built from this event stream.");
    uploadedDataset = nextDataset;
    runExperiment();
  } catch (error) {
    elements.dataStatus.textContent = error.message;
    elements.dataStatus.classList.add("error");
  }
});
elements.regenerate.addEventListener("click", () => {
  seed += 1;
  uploadedDataset = null;
  elements.file.value = "";
  runExperiment();
});
window.addEventListener("resize", () => {
  if (results) render();
});

runExperiment();
