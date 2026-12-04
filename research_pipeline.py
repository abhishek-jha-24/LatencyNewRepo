"""Offline Nasdaq ITCH 1.x replay, model comparison, and queue-aware simulation."""

from __future__ import annotations

import json
import math
import os
import time
import zipfile
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "data" / "raw" / "nasdaq_itch1_20030103.zip"
OUTPUT = ROOT / "data" / "processed"
EXPECTED_MESSAGES = 6_115_981
EXPECTED_PHYSICAL_LINES = 6_115_982
SEQUENCE_LENGTH = 20
HORIZON = 5
LABEL_THRESHOLD_BPS = 1.1
FEATURE_NAMES = [
    "imbalance",
    "spread_ticks",
    "momentum_5_bps",
    "micro_edge",
    "return_1_bps",
    "return_5_bps",
    "return_10_bps",
    "return_20_bps",
    "volatility_5_bps",
    "volatility_20_bps",
    "bid_depth_5",
    "ask_depth_5",
    "depth_imbalance",
    "relative_spread_bps",
    "imbalance_change",
    "spread_change_ticks",
    "microprice_offset_bps",
    "signed_depth_flow",
]
LABEL_NAMES = {0: "DOWN", 1: "STABLE", 2: "UP"}


def _integer(value: str, field: str, line_number: int) -> int:
    value = value.strip()
    if not value:
        raise ValueError(f"Empty {field} at ITCH line {line_number}.")
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"Invalid {field} at ITCH line {line_number}: {value!r}.") from exc


def _parse_itch1(line: str, line_number: int) -> dict | None:
    if len(line) < 9:
        raise ValueError(f"Short ITCH record at line {line_number}.")
    timestamp_ms = _integer(line[0:8], "timestamp", line_number)
    message_type = line[8]
    record = {"timestamp_ms": timestamp_ms, "type": message_type}

    if message_type == "A":
        if len(line) != 42:
            raise ValueError(f"Unexpected Add Order width {len(line)} at line {line_number}.")
        record.update(
            order_id=line[9:18].strip(),
            side=line[18],
            quantity=_integer(line[19:25], "quantity", line_number),
            symbol=line[25:33].strip(),
            price_ticks=_integer(line[33:41], "price", line_number),
        )
    elif message_type in ("X", "E"):
        expected_width = 24 if message_type == "X" else 33
        if len(line) != expected_width:
            raise ValueError(f"Unexpected {message_type} width {len(line)} at line {line_number}.")
        record.update(
            order_id=line[9:18].strip(),
            quantity=_integer(line[18:24], "quantity", line_number),
        )
    elif message_type == "D":
        if len(line) != 18:
            raise ValueError(f"Unexpected Delete width {len(line)} at line {line_number}.")
        record["order_id"] = line[9:18].strip()
    elif message_type == "U":
        if len(line) != 41:
            raise ValueError(f"Unexpected Replace width {len(line)} at line {line_number}.")
        record.update(
            old_order_id=line[9:18].strip(),
            order_id=line[18:27].strip(),
            quantity=_integer(line[27:33], "quantity", line_number),
            price_ticks=_integer(line[33:41], "price", line_number),
        )
    elif message_type == "P":
        if len(line) != 50:
            raise ValueError(f"Unexpected Trade width {len(line)} at line {line_number}.")
        record.update(
            order_id=line[9:18].strip(),
            side=line[18],
            quantity=_integer(line[19:25], "quantity", line_number),
            symbol=line[25:33].strip(),
            price_ticks=_integer(line[33:41], "price", line_number),
        )
    elif message_type == "S":
        record["event_code"] = line[9:10]
    return record


def _append_snapshot(
    points: list[dict],
    histories: dict[str, deque],
    symbol: str,
    timestamp_ms: int,
    raw_index: int,
    message_type: str,
    side: str,
    event_price: int,
    event_quantity: int,
    bids_by_price: dict[int, int],
    asks_by_price: dict[int, int],
    feature_time_samples: list[float],
) -> None:
    start = time.perf_counter()
    bids = sorted(
        ((price, size) for price, size in bids_by_price.items() if size > 0),
        reverse=True,
    )[:5]
    asks = sorted(
        ((price, size) for price, size in asks_by_price.items() if size > 0)
    )[:5]
    if not bids or not asks or bids[0][0] >= asks[0][0]:
        return

    bid_depth = sum(size for _, size in bids)
    ask_depth = sum(size for _, size in asks)
    total_depth = bid_depth + ask_depth
    imbalance = (bid_depth - ask_depth) / total_depth if total_depth else 0.0
    mid_ticks = (bids[0][0] + asks[0][0]) / 2.0
    spread_ticks = asks[0][0] - bids[0][0]
    history = histories[symbol]

    def return_bps(period: int) -> float:
        if len(history) < period:
            return 0.0
        old_mid = history[-period]["mid_ticks"]
        return (mid_ticks / old_mid - 1.0) * 10000.0

    returns = [
        (mid_ticks / history[index - 1]["mid_ticks"] - 1.0) * 10000.0
        for index in range(max(1, len(history) - 19), len(history))
    ]
    returns.append(return_bps(1))

    def volatility(period: int) -> float:
        values = returns[-period:]
        if len(values) < 2:
            return 0.0
        mean = sum(values) / len(values)
        return math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))

    relative_spread = spread_ticks / mid_ticks * 10000.0
    microprice = (
        asks[0][0] * bids[0][1] + bids[0][0] * asks[0][1]
    ) / max(1, bids[0][1] + asks[0][1])
    previous = history[-1] if history else None
    features = [
        imbalance,
        float(spread_ticks),
        return_bps(5),
        imbalance * relative_spread,
        return_bps(1),
        return_bps(5),
        return_bps(10),
        return_bps(20),
        volatility(5),
        volatility(20),
        float(bid_depth),
        float(ask_depth),
        (bid_depth - ask_depth) / total_depth if total_depth else 0.0,
        relative_spread,
        imbalance - previous["imbalance"] if previous else 0.0,
        float(spread_ticks - previous["spread_ticks"]) if previous else 0.0,
        (microprice / mid_ticks - 1.0) * 10000.0,
        (
            (bid_depth - previous["bid_depth"]) -
            (ask_depth - previous["ask_depth"])
        ) / max(1, total_depth) if previous else 0.0,
    ]
    point = {
        "timestamp_ms": timestamp_ms,
        "raw_index": raw_index,
        "type": message_type,
        "side": side,
        "event_price_ticks": event_price,
        "event_quantity": event_quantity,
        "mid_ticks": mid_ticks,
        "spread_ticks": spread_ticks,
        "imbalance": imbalance,
        "features": features,
        "bids": bids,
        "asks": asks,
        "bid_depth": bid_depth,
        "ask_depth": ask_depth,
    }
    points.append(point)
    history.append({
        "mid_ticks": mid_ticks,
        "spread_ticks": spread_ticks,
        "imbalance": imbalance,
        "bid_depth": bid_depth,
        "ask_depth": ask_depth,
    })
    feature_time_samples.append((time.perf_counter() - start) * 1000.0)


def load_itch1_symbol(
    archive_path: Path = ARCHIVE,
    symbol: str = "MSFT",
    progress: Callable[[float, str], None] | None = None,
) -> tuple[list[dict], dict]:
    """Replay the Nasdaq-hosted ITCH 1.x ASCII archive for one symbol."""
    if not archive_path.is_file():
        raise FileNotFoundError(f"Nasdaq ITCH archive not found: {archive_path}")
    orders: dict[str, tuple[str, int, int, int]] = {}
    books: dict[str, tuple[dict[int, int], dict[int, int]]] = {}
    histories: dict[str, deque] = defaultdict(lambda: deque(maxlen=20))
    points: list[dict] = []
    feature_times: list[float] = []
    type_counts: Counter[str] = Counter()
    symbol_messages = 0
    raw_count = 0
    previous_timestamp = -1

    with zipfile.ZipFile(archive_path) as archive:
        members = [member for member in archive.infolist() if member.filename.endswith(".txt")]
        if len(members) != 1:
            raise ValueError(f"Expected one ASCII message file in archive; found {len(members)}.")
        member = members[0]
        with archive.open(member) as source:
            raw_count = 0
            for physical_line_number, encoded_line in enumerate(source, start=1):
                try:
                    line = encoded_line.decode("ascii").rstrip("\r\n")
                except UnicodeDecodeError as exc:
                    raise ValueError(f"Non-ASCII data at archive line {physical_line_number}.") from exc
                if not line:
                    if physical_line_number == EXPECTED_PHYSICAL_LINES and raw_count == EXPECTED_MESSAGES:
                        continue
                    raise ValueError(f"Unexpected blank record at archive line {physical_line_number}.")
                raw_count += 1
                message = _parse_itch1(line, physical_line_number)
                message_type = message["type"]
                type_counts[message_type] += 1
                timestamp_ms = message["timestamp_ms"]
                if timestamp_ms < previous_timestamp:
                    raise ValueError(f"Feed timestamp moved backwards at message {raw_count}.")
                previous_timestamp = timestamp_ms

                event_symbol = ""
                event_side = ""
                event_price = 0
                event_quantity = 0
                if message_type == "A":
                    event_symbol = message["symbol"]
                    if event_symbol == symbol:
                        order_id = message["order_id"]
                        side = message["side"]
                        quantity = message["quantity"]
                        price = message["price_ticks"]
                        if not order_id or side not in ("B", "S") or quantity <= 0 or price <= 0:
                            raise ValueError(f"Invalid add-order fields at message {raw_count}.")
                        if order_id in orders:
                            raise ValueError(f"Duplicate active order {order_id} at message {raw_count}.")
                        bid_levels, ask_levels = books.setdefault(symbol, ({}, {}))
                        side_levels = bid_levels if side == "B" else ask_levels
                        side_levels[price] = side_levels.get(price, 0) + quantity
                        orders[order_id] = (symbol, side, price, quantity)
                        event_side, event_price, event_quantity = side, price, quantity
                elif message_type in ("X", "E", "D"):
                    order_id = message["order_id"]
                    order = orders.get(order_id)
                    if order:
                        event_symbol, event_side, event_price, remaining = order
                        quantity = remaining if message_type == "D" else message["quantity"]
                        if quantity <= 0 or quantity > remaining:
                            raise ValueError(f"Invalid cancel/execute quantity at message {raw_count}.")
                        bid_levels, ask_levels = books[event_symbol]
                        side_levels = bid_levels if event_side == "B" else ask_levels
                        updated = side_levels.get(event_price, 0) - quantity
                        if updated < 0:
                            raise ValueError(f"Negative book depth at message {raw_count}.")
                        if updated:
                            side_levels[event_price] = updated
                        else:
                            side_levels.pop(event_price, None)
                        if quantity == remaining:
                            orders.pop(order_id)
                        else:
                            orders[order_id] = (event_symbol, event_side, event_price, remaining - quantity)
                        event_quantity = quantity
                elif message_type == "U":
                    old_order_id = message["old_order_id"]
                    order = orders.get(old_order_id)
                    if order:
                        event_symbol, event_side, old_price, old_remaining = order
                        bid_levels, ask_levels = books[event_symbol]
                        side_levels = bid_levels if event_side == "B" else ask_levels
                        remaining_depth = side_levels.get(old_price, 0) - old_remaining
                        if remaining_depth < 0:
                            raise ValueError(f"Negative depth on replace at message {raw_count}.")
                        if remaining_depth:
                            side_levels[old_price] = remaining_depth
                        else:
                            side_levels.pop(old_price, None)
                        orders.pop(old_order_id)
                        new_order_id = message["order_id"]
                        new_quantity = message["quantity"]
                        new_price = message["price_ticks"]
                        if new_order_id in orders or new_quantity <= 0 or new_price <= 0:
                            raise ValueError(f"Invalid replace fields at message {raw_count}.")
                        side_levels[new_price] = side_levels.get(new_price, 0) + new_quantity
                        orders[new_order_id] = (event_symbol, event_side, new_price, new_quantity)
                        event_price, event_quantity = new_price, new_quantity
                elif message_type == "P":
                    event_symbol = message["symbol"]
                    if event_symbol == symbol:
                        event_side = message["side"]
                        event_price = message["price_ticks"]
                        event_quantity = message["quantity"]
                elif message_type == "S":
                    pass
                else:
                    raise ValueError(f"Unsupported Nasdaq ITCH 1.x message type {message_type!r} at line {raw_count}.")

                if event_symbol == symbol and message_type in ("A", "X", "E", "D", "U", "P"):
                    symbol_messages += 1
                    bid_levels, ask_levels = books.setdefault(symbol, ({}, {}))
                    _append_snapshot(
                        points, histories, symbol, timestamp_ms, raw_count - 1,
                        message_type, event_side, event_price, event_quantity,
                        bid_levels, ask_levels, feature_times,
                    )

                if progress and raw_count % 100_000 == 0:
                    progress(raw_count / EXPECTED_MESSAGES * 0.55, f"Replaying {raw_count:,} / {EXPECTED_MESSAGES:,} Nasdaq messages")

    if raw_count != EXPECTED_MESSAGES:
        raise ValueError(
            f"Dataset row count mismatch: expected {EXPECTED_MESSAGES:,}, found {raw_count:,}."
        )
    if len(points) < SEQUENCE_LENGTH + HORIZON + 20:
        raise ValueError(f"Not enough reconstructed {symbol} snapshots: {len(points):,}.")

    metadata = {
        "source_file": member.filename,
        "dataset_rows": raw_count,
        "archive_physical_lines": EXPECTED_PHYSICAL_LINES,
        "message_counts": dict(type_counts),
        "symbol": symbol,
        "symbol_messages": symbol_messages,
        "reconstructed_snapshots": len(points),
        "feature_latency_p95_ms": float(np.percentile(feature_times, 95)) if feature_times else 0.0,
        "date": "2003-01-03",
        "protocol": "Nasdaq ITCH 1.x legacy fixed-width ASCII",
        "price_scale": "price_ticks * 0.0001 USD",
        "timestamp_scale": "milliseconds since midnight",
    }
    return points, metadata


class GRUClassifier(nn.Module):
    def __init__(self, feature_count: int, hidden_size: int = 32) -> None:
        super().__init__()
        self.gru = nn.GRU(feature_count, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, 3)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        _, hidden = self.gru(sequence)
        return self.output(hidden[-1])


def _class_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(f1_score(actual, predicted, labels=[0, 1, 2], average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=[0, 1, 2]).tolist(),
    }


def _sequence_batch(features: np.ndarray, indexes: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    scaled = scaler.transform(features)
    output = np.empty((len(indexes), SEQUENCE_LENGTH, features.shape[1]), dtype=np.float32)
    for row, index in enumerate(indexes):
        output[row] = scaled[index - SEQUENCE_LENGTH + 1:index + 1]
    return output


def _train_gru(
    features: np.ndarray,
    labels: np.ndarray,
    train_indexes: np.ndarray,
    validation_indexes: np.ndarray,
    test_indexes: np.ndarray,
    scaler: StandardScaler,
    progress: Callable[[float, str], None] | None,
) -> tuple[np.ndarray, np.ndarray, float, GRUClassifier, dict]:
    torch.manual_seed(295)
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_sequences = _sequence_batch(features, train_indexes, scaler)
    validation_sequences = _sequence_batch(features, validation_indexes, scaler)
    test_sequences = _sequence_batch(features, test_indexes, scaler)
    train_labels = labels[train_indexes].astype(np.int64)
    validation_labels = labels[validation_indexes].astype(np.int64)
    test_labels = labels[test_indexes].astype(np.int64)

    max_train_rows = int(os.environ.get("LOB_GRU_MAX_ROWS", "500000"))
    if len(train_sequences) > max_train_rows:
        selected = np.linspace(0, len(train_sequences) - 1, max_train_rows, dtype=np.int64)
        train_sequences = train_sequences[selected]
        train_labels = train_labels[selected]

    train_tensor = TensorDataset(
        torch.from_numpy(train_sequences),
        torch.from_numpy(train_labels),
    )
    generator = torch.Generator().manual_seed(295)
    loader = DataLoader(train_tensor, batch_size=512, shuffle=True, generator=generator)
    class_counts = np.bincount(train_labels, minlength=3).astype(np.float32)
    weights = class_counts.sum() / np.maximum(class_counts, 1.0)
    weights /= weights.mean()
    model = GRUClassifier(len(FEATURE_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    epochs = int(os.environ.get("LOB_GRU_EPOCHS", "3"))
    for epoch in range(epochs):
        model.train()
        for batch_index, (batch_x, batch_y) in enumerate(loader):
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if progress and batch_index % 100 == 0:
                ratio = (epoch + batch_index / max(1, len(loader))) / epochs
                progress(0.65 + ratio * 0.2, f"Training GRU · epoch {epoch + 1}/{epochs}")

    def predict_probabilities(sequences: np.ndarray) -> np.ndarray:
        model.eval()
        chunks = []
        with torch.no_grad():
            for start in range(0, len(sequences), 2048):
                batch = torch.from_numpy(sequences[start:start + 2048]).to(device)
                chunks.append(torch.softmax(model(batch), dim=1).cpu().numpy())
        return np.concatenate(chunks, axis=0)

    validation_probabilities = predict_probabilities(validation_sequences)
    test_probabilities = predict_probabilities(test_sequences)
    latency_samples = []
    model.eval()
    with torch.no_grad():
        for index in np.linspace(0, len(test_sequences) - 1, min(200, len(test_sequences)), dtype=np.int64):
            sample = torch.from_numpy(test_sequences[index:index + 1]).to(device)
            start = time.perf_counter()
            model(sample)
            latency_samples.append((time.perf_counter() - start) * 1000.0)
    latency_p95 = float(np.percentile(latency_samples, 95)) if latency_samples else 0.0
    info = {
        "device": str(device),
        "epochs": epochs,
        "trained_rows": len(train_labels),
        "sequence_length": SEQUENCE_LENGTH,
        "hidden_size": 32,
    }
    return validation_probabilities, test_probabilities, latency_p95, model, info


def _market_vwap(levels: list[tuple[int, int]], quantity: int) -> tuple[float, int]:
    remaining = quantity
    notional = 0.0
    filled = 0
    for price, available in levels:
        take = min(remaining, available)
        notional += price * take
        filled += take
        remaining -= take
        if remaining <= 0:
            break
    return (notional / filled if filled else 0.0), filled


def simulate_queue_replay(
    points: list[dict],
    test_indexes: np.ndarray,
    predictions: np.ndarray,
    latency_p95_ms: float,
    routing_delay_events: int,
    order_quantity: int = 100,
) -> dict:
    """Conservative passive-touch queue simulation with partial fills and book-walk exits."""
    maker_fee_bps = 0.2
    taker_fee_bps = 1.5
    cancellation_ahead_credit = 0.5
    queue_timeout_events = 100
    cumulative = 0.0
    curve = []
    trades = []
    submitted = 0
    skipped_overlap = 0
    blocked_until = -1
    end = len(points)
    for point_index, predicted in zip(test_indexes, predictions):
        point_index = int(point_index)
        if point_index <= blocked_until:
            skipped_overlap += 1
            continue
        if int(predicted) == 1:
            curve.append(cumulative)
            continue
        decision = points[point_index]
        arrival_time = decision["timestamp_ms"] + math.ceil(max(0.001, latency_p95_ms))
        arrival = point_index + 1
        while arrival < end and points[arrival]["timestamp_ms"] < arrival_time:
            arrival += 1
        arrival += routing_delay_events
        if arrival >= end:
            curve.append(cumulative)
            continue
        direction = 1 if int(predicted) == 2 else -1
        entry_book = points[arrival]["bids" if direction > 0 else "asks"]
        if not entry_book:
            curve.append(cumulative)
            continue
        limit_price, queue_ahead = entry_book[0]
        queue_ahead = float(queue_ahead)
        remaining = order_quantity
        filled = 0
        first_fill_index = None
        submitted += 1
        stop = min(end, arrival + queue_timeout_events)
        for replay_index in range(arrival + 1, stop):
            if first_fill_index is not None and replay_index > first_fill_index + HORIZON:
                break
            update = points[replay_index]
            if update["side"] != ("B" if direction > 0 else "S") or update["event_price_ticks"] != limit_price:
                continue
            if update["type"] == "X":
                queue_ahead = max(0.0, queue_ahead - update["event_quantity"] * cancellation_ahead_credit)
            elif update["type"] == "E":
                executed = update["event_quantity"]
                consumed_ahead = min(queue_ahead, executed)
                queue_ahead -= consumed_ahead
                executable = executed - consumed_ahead
                fill = min(remaining, executable)
                if fill:
                    filled += fill
                    remaining -= fill
                    if first_fill_index is None:
                        first_fill_index = replay_index
                if remaining == 0:
                    break
        if not filled or first_fill_index is None:
            curve.append(cumulative)
            continue

        exit_index = min(first_fill_index + HORIZON, end - 1)
        exit_book = points[exit_index]["bids" if direction > 0 else "asks"]
        exit_price, exit_quantity = _market_vwap(exit_book, filled)
        if not exit_quantity:
            curve.append(cumulative)
            continue
        entry_price = limit_price
        gross_bps = direction * (exit_price / entry_price - 1.0) * 10000.0
        visible_exit_depth = max(1, sum(size for _, size in exit_book))
        impact_bps = 1.0 * exit_quantity / visible_exit_depth
        net_bps = gross_bps - maker_fee_bps - taker_fee_bps - impact_bps
        cumulative += net_bps
        blocked_until = exit_index
        trades.append({
            "decision_index": point_index,
            "entry_index": arrival,
            "first_fill_index": first_fill_index,
            "exit_index": exit_index,
            "direction": "UP" if direction > 0 else "DOWN",
            "submitted_quantity": order_quantity,
            "filled_quantity": filled,
            "exited_quantity": exit_quantity,
            "entry_price": entry_price / 10000.0,
            "exit_vwap": exit_price / 10000.0,
            "net_bps": net_bps,
        })
        curve.append(cumulative)

    return {
        "net_pnl_bps": cumulative,
        "signals_submitted": submitted,
        "filled_trades": len(trades),
        "partial_entries": sum(t["filled_quantity"] < order_quantity for t in trades),
        "partial_exits": sum(t["exited_quantity"] < t["filled_quantity"] for t in trades),
        "skipped_overlapping_signals": skipped_overlap,
        "maker_fee_bps": maker_fee_bps,
        "taker_fee_bps": taker_fee_bps,
        "queue_cancel_credit": cancellation_ahead_credit,
        "queue_timeout_events": queue_timeout_events,
        "trade_examples": trades[:20],
        "equity_curve": curve[::max(1, len(curve) // 300)],
    }


def run_research_pipeline(
    symbol: str = "MSFT",
    routing_delay_events: int = 2,
    progress: Callable[[float, str], None] | None = None,
) -> dict:
    if progress:
        progress(0.01, "Reading Nasdaq ITCH 1.x archive")
    points, metadata = load_itch1_symbol(symbol=symbol, progress=progress)
    if progress:
        progress(0.58, f"Building {len(points):,} {symbol} book snapshots and labels")

    features = np.asarray([point["features"] for point in points], dtype=np.float32)
    raw_indexes = np.asarray([point["raw_index"] for point in points], dtype=np.int64)
    mids = np.asarray([point["mid_ticks"] for point in points], dtype=np.float64)
    count = len(points)
    train_cutoff = int(metadata["dataset_rows"] * 0.70)
    validation_cutoff = int(metadata["dataset_rows"] * 0.85)
    eligible = np.arange(SEQUENCE_LENGTH - 1, count - HORIZON, dtype=np.int64)
    forward_returns = (mids[eligible + HORIZON] / mids[eligible] - 1.0) * 10000.0
    labels = np.where(
        forward_returns > LABEL_THRESHOLD_BPS,
        2,
        np.where(forward_returns < -LABEL_THRESHOLD_BPS, 0, 1),
    ).astype(np.int64)
    point_labels = np.ones(count, dtype=np.int64)
    point_labels[eligible] = labels
    row_raw = raw_indexes[eligible]
    target_raw = raw_indexes[eligible + HORIZON]
    train_mask = (row_raw < train_cutoff) & (target_raw < train_cutoff)
    validation_mask = (row_raw >= train_cutoff) & (row_raw < validation_cutoff) & (target_raw < validation_cutoff)
    test_mask = row_raw >= validation_cutoff
    all_x = features[eligible]
    train_x, train_y = all_x[train_mask], labels[train_mask]
    validation_x, validation_y = all_x[validation_mask], labels[validation_mask]
    test_x, test_y = all_x[test_mask], labels[test_mask]
    train_indexes = eligible[train_mask]
    validation_indexes = eligible[validation_mask]
    test_indexes = eligible[test_mask]
    if min(len(train_x), len(validation_x), len(test_x)) == 0:
        raise ValueError(f"Chronological split is empty for {symbol}; choose a more active symbol.")
    if set(np.unique(train_y)) != {0, 1, 2}:
        raise ValueError(f"Training partition for {symbol} does not contain all 3 labels.")

    scaler = StandardScaler()
    scaler.fit(train_x)
    train_scaled = scaler.transform(train_x).astype(np.float32)
    validation_scaled = scaler.transform(validation_x).astype(np.float32)
    test_scaled = scaler.transform(test_x).astype(np.float32)
    if progress:
        progress(0.60, f"Training Logistic Regression on {len(train_y):,} training rows")

    logistic = LogisticRegression(
        max_iter=500,
        class_weight="balanced",
        random_state=295,
        solver="lbfgs",
    )
    logistic.fit(train_scaled, train_y)
    logistic_validation_prob = logistic.predict_proba(validation_scaled)
    logistic_test_prob = logistic.predict_proba(test_scaled)

    if progress:
        progress(0.63, f"Training XGBoost on {len(train_y):,} training rows")
    xgb = XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        n_estimators=120,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.85,
        reg_lambda=1.0,
        tree_method="hist",
        eval_metric="mlogloss",
        early_stopping_rounds=15,
        n_jobs=max(1, min(8, os.cpu_count() or 1)),
        random_state=295,
    )
    xgb.fit(
        train_x,
        train_y,
        eval_set=[(validation_x, validation_y)],
        verbose=False,
    )
    xgb_validation_prob = xgb.predict_proba(validation_x)
    xgb_test_prob = xgb.predict_proba(test_x)

    if progress:
        progress(0.65, f"Training GRU on {len(train_y):,} labelled training rows")
    gru_validation_prob, gru_test_prob, gru_latency, gru, gru_info = _train_gru(
        features,
        point_labels,
        train_indexes,
        validation_indexes,
        test_indexes,
        scaler,
        progress,
    )

    def batched_latency(predict: Callable[[np.ndarray], np.ndarray], values: np.ndarray) -> float:
        samples = []
        for index in np.linspace(0, len(values) - 1, min(200, len(values)), dtype=np.int64):
            start = time.perf_counter()
            predict(values[index:index + 1])
            samples.append((time.perf_counter() - start) * 1000.0)
        return float(np.percentile(samples, 95)) if samples else 0.0

    logistic_latency = batched_latency(logistic.predict_proba, test_scaled)
    xgb_latency = batched_latency(xgb.predict_proba, test_x)
    rule_latency = batched_latency(
        lambda values: np.asarray([_rule_prediction(row) for row in values]),
        test_x,
    )
    model_predictions = {
        "rule": (
            np.asarray([_rule_prediction(row) for row in test_x]),
            np.asarray([_rule_prediction(row, confidence=True) for row in test_x]),
            rule_latency,
            np.asarray([_rule_prediction(row) for row in validation_x]),
        ),
        "logistic": (
            logistic_test_prob.argmax(axis=1),
            logistic_test_prob.max(axis=1),
            logistic_latency,
            logistic_validation_prob.argmax(axis=1),
        ),
        "xgboost": (
            xgb_test_prob.argmax(axis=1),
            xgb_test_prob.max(axis=1),
            xgb_latency,
            xgb_validation_prob.argmax(axis=1),
        ),
        "gru": (
            gru_test_prob.argmax(axis=1),
            gru_test_prob.max(axis=1),
            gru_latency,
            gru_validation_prob.argmax(axis=1),
        ),
    }

    result_models = {}
    for model_key, (predicted, confidence, latency, validation_predicted) in model_predictions.items():
        test_metrics = _class_metrics(test_y, predicted)
        validation_metrics = _class_metrics(validation_y, validation_predicted)
        simulation = simulate_queue_replay(
            points,
            test_indexes,
            predicted,
            latency,
            routing_delay_events,
        )
        result_models[model_key] = {
            "name": {
                "rule": "Imbalance rule",
                "logistic": "Logistic Regression",
                "xgboost": "XGBoost",
                "gru": "GRU",
            }[model_key],
            "test": test_metrics,
            "validation": validation_metrics,
            "latency_p95_ms": latency,
            "net_pnl_bps": simulation["net_pnl_bps"],
            "simulation": simulation,
            "prediction_examples": [
                {
                    "timestamp": _iso_time(points[int(index)]["timestamp_ms"]),
                    "class": LABEL_NAMES[int(predicted[position])],
                    "confidence": float(confidence[position]),
                    "latency_ms": latency,
                    "actual": LABEL_NAMES[int(test_y[position])],
                }
                for position, index in enumerate(test_indexes[:10])
            ],
        }

    metadata.update({
        "feature_count": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "sequence_length": SEQUENCE_LENGTH,
        "label_horizon_snapshots": HORIZON,
        "label_threshold_bps": LABEL_THRESHOLD_BPS,
        "train_rows": len(train_y),
        "validation_rows": len(validation_y),
        "test_rows": len(test_y),
        "purged_boundary_rows": int(len(eligible) - len(train_y) - len(validation_y) - len(test_y)),
        "label_distribution": {
            LABEL_NAMES[label]: int(np.count_nonzero(labels == label))
            for label in (0, 1, 2)
        },
        "preprocessing_fit": "training partition only",
        "gru_training": gru_info,
        "execution_delay_events": routing_delay_events,
    })

    result = {
        "metadata": metadata,
        "models": result_models,
        "example_book": _book_example(points[int(test_indexes[len(test_indexes) // 2])]),
        "timeline": _timeline(points, test_indexes),
    }

    OUTPUT.mkdir(parents=True, exist_ok=True)
    symbol_slug = symbol.replace("/", "_")
    import joblib

    joblib.dump(logistic, OUTPUT / f"nasdaq_itch1_{symbol_slug}_logistic.joblib")
    xgb.save_model(OUTPUT / f"nasdaq_itch1_{symbol_slug}_xgboost.json")
    torch.save(gru.state_dict(), OUTPUT / f"nasdaq_itch1_{symbol_slug}_gru.pt")
    np.savez_compressed(
        OUTPUT / f"nasdaq_itch1_{symbol_slug}_scaler.npz",
        mean=scaler.mean_,
        scale=scaler.scale_,
        feature_names=np.asarray(FEATURE_NAMES),
    )
    (OUTPUT / f"nasdaq_itch1_{symbol_slug}_results.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    if progress:
        progress(1.0, "Nasdaq replay, model evaluation, and simulator complete")
    return result


def _rule_prediction(features: np.ndarray, confidence: bool = False) -> int | float:
    score = float(features[0]) * 0.8 + float(features[2]) * 0.012
    label = 2 if score > 0.14 else 0 if score < -0.14 else 1
    if confidence:
        return min(0.94, 0.51 + abs(score) * 0.34)
    return label


def _iso_time(timestamp_ms: int) -> str:
    milliseconds = datetime(2003, 1, 3, tzinfo=timezone.utc).timestamp() * 1000 + timestamp_ms
    return datetime.fromtimestamp(milliseconds / 1000, tz=timezone.utc).isoformat()


def _book_example(point: dict) -> dict:
    return {
        "timestamp": _iso_time(point["timestamp_ms"]),
        "mid": point["mid_ticks"] / 10000.0,
        "spread": point["spread_ticks"] / 10000.0,
        "imbalance": point["imbalance"],
        "bids": [{"price": price / 10000.0, "size": size} for price, size in point["bids"]],
        "asks": [{"price": price / 10000.0, "size": size} for price, size in point["asks"]],
    }


def _timeline(points: list[dict], test_indexes: np.ndarray, max_points: int = 600) -> list[dict]:
    if not len(test_indexes):
        return []
    selected = test_indexes[::max(1, len(test_indexes) // max_points)]
    if selected[-1] != test_indexes[-1]:
        selected = np.append(selected, test_indexes[-1])
    return [
        {
            "timestamp": _iso_time(points[int(index)]["timestamp_ms"]),
            "mid": points[int(index)]["mid_ticks"] / 10000.0,
        }
        for index in selected[:max_points]
    ]
