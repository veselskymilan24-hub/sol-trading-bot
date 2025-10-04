"""
Profi trading bot pro SOL/USDT - live paper trading s indikátory.
Ukládá logy a paper obchody do souborů.
"""

import ccxt
import pandas as pd
import numpy as np
import time
from datetime import datetime, timezone
import os

# ===== CONFIG =====
MODE = "live"               # "live" nebo "backtest"
SYMBOL = "SOL/USDT"
TIMEFRAME_FAST = "1m"
TIMEFRAME_SLOW = "15m"
LOOKBACK = 500
LOG_FILE = "sol_bot_log.txt"
TRADE_LOG = "sol_bot_trade_log.csv"

# Strategie / risk
START_BALANCE = 1000.0
RISK_PCT = 0.01           # 1% kapitálu na jeden trade
FEE_PCT = 0.001           # odhad poplatku 0.1%
SMA_WINDOW = 20
RSI_WINDOW = 14
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9
BB_WINDOW = 20
BB_STD = 2
ATR_WINDOW = 14

MIN_SIGNALS_TO_BUY = 2
PROFIT_TARGET_PCT = 0.007
STOP_LOSS_ATR_MULT = 1.0
TRAILING_STOP_PCT = 0.004
POLL_INTERVAL = 5

# Exchange
exchange = ccxt.binance({'enableRateLimit': True})

# ===== Logging =====
def now_iso():
    return datetime.now(timezone.utc).isoformat()

def log(msg):
    line = f"{now_iso()}  {msg}"
    print(line)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")

def log_trade(ts, action, price, qty, balance):
    row = {"timestamp": ts, "action": action, "price": price, "qty": qty, "balance": balance}
    df = pd.DataFrame([row])
    df.to_csv(TRADE_LOG, mode="a", header=not os.path.exists(TRADE_LOG), index=False)

# ===== Indicators =====
def compute_rsi(series, window=RSI_WINDOW):
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    ma_up = up.ewm(alpha=1/window, adjust=False).mean()
    ma_down = down.ewm(alpha=1/window, adjust=False).mean()
    rs = ma_up / ma_down.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    return rsi

def compute_macd(series, fast=MACD_FAST, slow=MACD_SLOW, signal=MACD_SIGNAL):
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    sig = macd.ewm(span=signal, adjust=False).mean()
    return macd, sig

def compute_bollinger(series, window=BB_WINDOW, num_std=BB_STD):
    sma = series.rolling(window).mean()
    std = series.rolling(window).std()
    upper = sma + num_std * std
    lower = sma - num_std * std
    return upper, lower

def compute_atr(df, window=ATR_WINDOW):
    high_low = df['high'] - df['low']
    high_close = (df['high'] - df['close'].shift(1)).abs()
    low_close = (df['low'] - df['close'].shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr = tr.rolling(window=window).mean()
    return atr

# ===== Data fetch =====
def fetch_ohlcv_df(symbol, timeframe, limit=LOOKBACK):
    raw = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(raw, columns=['ts','open','high','low','close','vol'])
    df['ts'] = pd.to_datetime(df['ts'], unit='ms')
    return df

# ===== Decision Engine =====
def analyze(df_fast, df_slow):
    out = {}
    price = float(df_fast['close'].iloc[-1])
    out['price'] = price
    out['sma'] = df_fast['close'].rolling(SMA_WINDOW).mean().iloc[-1]
    out['rsi'] = compute_rsi(df_fast['close']).iloc[-1]
    macd, sig = compute_macd(df_fast['close'])
    out['macd'] = macd.iloc[-1]
    out['macd_sig'] = sig.iloc[-1]
    bb_upper, bb_lower = compute_bollinger(df_fast['close'])
    out['bb_lower'] = bb_lower.iloc[-1]
    out['bb_upper'] = bb_upper.iloc[-1]
    out['atr'] = compute_atr(df_fast).iloc[-1]
    out['slow_sma'] = df_slow['close'].rolling(SMA_WINDOW).mean().iloc[-1]

    vol_factor = (out['atr'] / price) if price > 0 else 0
    out['rsi_threshold'] = max(28, 40 - min(10, vol_factor * 2000))

    signals = 0
    if price < out['sma'] * (1 - 0.003):
        signals += 1
    if out['rsi'] < out['rsi_threshold']:
        signals += 1
    if out['macd'] > out['macd_sig']:
        signals += 1
    if price <= out['bb_lower']:
        signals += 1
    out['buy_signals'] = signals
    out['trend_confirm'] = price > out['slow_sma']
    return out

# ===== Sizing =====
def size_from_risk(balance_usdt, entry_price, stop_price):
    risk_usdt = balance_usdt * RISK_PCT
    distance = max(1e-8, abs(entry_price - stop_price))
    qty = risk_usdt / distance
    return qty

# ===== Live loop =====
def live_loop():
    log(f"bot starting in MODE=live, SYMBOL={SYMBOL}")
    balance = START_BALANCE
    position = {"qty": 0.0, "entry": None, "stop": None, "trailing": None}

    while True:
        try:
            df_fast = fetch_ohlcv_df(SYMBOL, TIMEFRAME_FAST)
            df_slow = fetch_ohlcv_df(SYMBOL, TIMEFRAME_SLOW)
            metrics = analyze(df_fast, df_slow)
            price = metrics['price']
            now = now_iso()

            if position['qty'] == 0.0:
                if metrics['buy_signals'] >= MIN_SIGNALS_TO_BUY and metrics['trend_confirm']:
                    stop = price - metrics['atr'] * STOP_LOSS_ATR_MULT
                    qty = size_from_risk(balance, price, stop)
                    if qty <= 0:
                        log(f"[{now}] SKIP buy - qty<=0")
                    else:
                        cost = qty * price
                        balance -= cost
                        position = {"qty": qty, "entry": price, "stop": stop, "trailing": price * (1 - TRAILING_STOP_PCT)}
                        log(f"[{now}] PAPER BUY price={price:.2f} qty={qty:.6f} balance={balance:.2f} signals={metrics['buy_signals']}")
                        log_trade(now, "PAPER_BUY", price, qty, balance)
                else:
                    log(f"[{now}] No action. price={price:.2f}, signals={metrics['buy_signals']}")
            else:
                # check TP
                if price >= position['entry'] * (1 + PROFIT_TARGET_PCT):
                    gross = position['qty'] * price
                    fee = gross * FEE_PCT
                    balance += gross - fee
                    log(f"[{now}] PAPER SELL_TP price={price:.2f} qty={position['qty']:.6f} balance={balance:.2f}")
                    log_trade(now, "PAPER_SELL_TP", price, position['qty'], balance)
                    position = {"qty": 0.0, "entry": None, "stop": None, "trailing": None}
                elif price <= position['stop']:
                    gross = position['qty'] * price
                    fee = gross * FEE_PCT
                    balance += gross - fee
                    log(f"[{now}] PAPER SELL_SL price={price:.2f} qty={position['qty']:.6f} balance={balance:.2f}")
                    log_trade(now, "PAPER_SELL_SL", price, position['qty'], balance)
                    position = {"qty": 0.0, "entry": None, "stop": None, "trailing": None}
                else:
                    new_trail = max(position['trailing'], price * (1 - TRAILING_STOP_PCT))
                    if new_trail > position['trailing']:
                        position['trailing'] = new_trail
                        position['stop'] = max(position['stop'], position['trailing'])
                        log(f"[{now}] Trailing updated -> {position['trailing']:.2f}")
            time.sleep(POLL_INTERVAL)
        except KeyboardInterrupt:
            log("KeyboardInterrupt received. Exiting live loop.")
            break
        except Exception as e:
            log(f"Runtime error: {e}")
            time.sleep(POLL_INTERVAL)

# ===== Entry point =====
if __name__ == "__main__":
    if not os.path.exists(LOG_FILE):
        open(LOG_FILE, "w", encoding="utf-8").close()
    if not os.path.exists(TRADE_LOG):
        open(TRADE_LOG, "w", encoding="utf-8").close()

    live_loop()
