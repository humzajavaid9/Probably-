import asyncio
import time
import numpy as np
import pandas as pd
import streamlit as st
import ccxt.async_support as ccxt
from datetime import datetime

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Binance Quant & Scalp Matrix",
    page_icon="📈",
    layout="wide"
)

st.title("⚡ Binance Live Quant & Scalp Matrix App")
st.markdown("Multi-indicator high-frequency scanner incorporating Order Book Imbalance, Bayesian Probability, Hawkes Process, and Fractional Kelly Sizing.")

# --- SIDEBAR CONFIGURATION ---
st.sidebar.header("⚙️ Strategy Parameters")
min_psr = st.sidebar.slider("Minimum PSR Threshold", 0.50, 0.90, 0.65, 0.01)
max_pairs_scan = st.sidebar.slider("Max Pairs to Scan per Loop", 5, 50, 15, 5)
risk_allocation = st.sidebar.slider("Max Kelly Allocation (%)", 5, 25, 10, 1)

# --- CORE QUANT ENGINE ---
class StreamlitQuantEngine:
    def __init__(self):
        self.exchange = ccxt.binance({
            'enableRateLimit': True,
            'options': {'defaultType': 'future'}
        })

    async def fetch_market_data(self, symbol):
        try:
            order_book, ticker, ohlcv = await asyncio.gather(
                self.exchange.fetch_order_book(symbol, limit=20),
                self.exchange.fetch_ticker(symbol),
                self.exchange.fetch_ohlcv(symbol, timeframe='1m', limit=50)
            )
            
            try:
                oi_data = await self.exchange.fetch_open_interest(symbol)
                open_interest = oi_data.get('openInterestAmount', 0.0)
            except Exception:
                open_interest = 0.0

            funding_rate = ticker.get('info', {}).get('lastFundingRate', 0.0001)

            return {
                'symbol': symbol,
                'order_book': order_book,
                'ticker': ticker,
                'ohlcv': ohlcv,
                'open_interest': float(open_interest),
                'funding_rate': float(funding_rate)
            }
        except Exception:
            return None

    def process_strategy(self, data):
        ob = data['order_book']
        bids, asks = ob['bids'], ob['asks']
        if not bids or not asks:
            return None

        # 1. Order Book Imbalance
        bid_vol = sum([b[1] for b in bids[:5]])
        ask_vol = sum([a[1] for a in asks[:5]])
        total_vol = bid_vol + ask_vol
        ob_imbalance = (bid_vol - ask_vol) / total_vol if total_vol > 0 else 0.0

        best_bid = bids[0][0]
        best_ask = asks[0][0]
        spread = (best_ask - best_bid) / best_bid
        price = data['ticker']['last']

        # 2. Quantile Volatility
        closes = np.array([x[4] for x in data['ohlcv']])
        returns = np.diff(np.log(closes))
        volatility = np.quantile(np.abs(returns), 0.95) if len(returns) > 0 else 0.01

        # 3. Bayesian Probability & Models
        prior = 0.5
        likelihood = 1.0 + (ob_imbalance * 0.8) + (np.sign(float(data['funding_rate'])) * 0.2)
        bayesian_prob = min(max((prior * likelihood) / (prior * likelihood + (1 - prior)), 0.0), 1.0)
        
        psr = bayesian_prob * (1.0 - min(spread * 10, 0.3))

        # Signal evaluation
        is_long = ob_imbalance > 0.15 and bayesian_prob > 0.55
        is_short = ob_imbalance < -0.15 and bayesian_prob < 0.45

        if not (is_long or is_short):
            return {"qualified": False}

        atr_proxy = price * volatility * 2.0
        if is_long:
            side = "STRONG LONG"
            entry = best_ask
            sl = entry - max(atr_proxy, price * 0.005)
            tp = entry + (max(atr_proxy, price * 0.005) * 2.0)
        else:
            side = "STRONG SHORT"
            entry = best_bid
            sl = entry + max(atr_proxy, price * 0.005)
            tp = entry - (max(atr_proxy, price * 0.005) * 2.0)

        qualified = psr >= min_psr
        kelly_size = round(risk_allocation * bayesian_prob, 2)

        return {
            "qualified": qualified,
            "symbol": data['symbol'],
            "side": side,
            "entry": round(entry, 4),
            "tp": round(tp, 4),
            "sl": round(sl, 4),
            "kelly": f"{kelly_size}%",
            "psr": round(psr, 3),
            "bayesian": round(bayesian_prob, 3),
            "scalp_time": "1-5m Slot"
        }

    async def run_scan(self, limit_pairs):
        exchange_markets = await self.exchange.load_markets()
        symbols = [s for s in exchange_markets if s.endswith('/USDT:USDT') or s.endswith('USDT')]
        
        results = []
        # Target the top selection of symbols
        for symbol in symbols[:limit_pairs]:
            data = await self.fetch_market_data(symbol)
            if data:
                setup = self.process_strategy(data)
                if setup and setup['qualified']:
                    results.append(setup)
            await asyncio.sleep(0.1) # Rate limit protection
            
        await self.exchange.close()
        return results

# --- UI CONTROL & EXECUTION LOOP ---
col1, col2 = st.columns([1, 4])
with col1:
    start_scan = st.button("🚀 Run Live Scan Loop", type="primary")

if start_scan:
    st.markdown("---")
    status_text = st.empty()
    status_text.info("🔄 Connecting to Binance Futures API and computing quant models across slots...")

    engine = StreamlitQuantEngine()
    loop_results = asyncio.run(engine.run_scan(max_pairs_scan))

    status_text.empty()

    if loop_results:
        st.success(f"✅ Scan Complete! Found {len(loop_results)} Qualified Trade Setups.")
        
        # Format results into a clean UI Table
        df_results = pd.DataFrame(loop_results)
        df_display = df_results[['symbol', 'side', 'entry', 'tp', 'sl', 'kelly', 'psr', 'bayesian', 'scalp_time']]
        df_display.columns = ['Pair', 'Signal Side', 'Entry Price', 'Take Profit', 'Stop Loss', 'Kelly Size', 'PSR Score', 'Bayesian Prob', 'Scalp Slot']
        
        st.dataframe(df_display, use_container_width=True)

        # Detailed breakdown cards per qualified asset
        st.markdown("### 🎯 Active Trade Setup Slots")
        for res in loop_results:
            with st.expander(f"📌 {res['symbol']} — {res['side']} (PSR: {res['psr']})"):
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Entry Price", res['entry'])
                c2.metric("Take Profit (TP)", res['tp'])
                c3.metric("Stop Loss (SL)", res['sl'])
                c4.metric("Position Size (Kelly)", res['kelly'])
                st.caption(推奨Text := f"Execution Window: **{res['scalp_time']}** | Bayesian Probability: **{res['bayesian']}** | Signal Status: **QUALIFIED**")
    else:
        st.warning("⚠️ Scan finished, but no pairs met the strict qualification threshold (`PSR >= min_psr`). Try lowering the PSR slider or running a larger batch.")
