import pandas as pd
import numpy as np
from alpaca_trade_api.stream import Stream
import torch
from collections import deque

class StockDataPipeline:
    """
    Handles live stock data ingestion via Alpaca Markets and pre-processes it
    for the Symplectic ML model.
    """
    def __init__(self, api_key, api_secret, base_url='https://paper-api.alpaca.markets', symbols=['AAPL']):
        self.api_key = api_key
        self.api_secret = api_secret
        self.base_url = base_url
        self.symbols = symbols
        self.stream = Stream(api_key, api_secret, base_url, data_feed='sip')

        # State for normalization
        self.running_mean = {s: 0.0 for s in symbols}
        self.running_std = {s: 1.0 for s in symbols}
        self.count = {s: 0 for s in symbols}

        # Buffer for online learning: stores (q, p) pairs
        # q = normalized price, p = normalized momentum
        self.buffer = {s: deque(maxlen=1000) for s in symbols}
        self.last_prices = {s: None for s in symbols}

    def _normalize(self, symbol, price):
        """Update running stats and return z-score normalized price."""
        self.count[symbol] += 1
        n = self.count[symbol]

        old_mean = self.running_mean[symbol]
        self.running_mean[symbol] += (price - old_mean) / n

        # Simplification: Using a simple running std update
        # In production, use Welford's algorithm
        self.running_std[symbol] = np.sqrt(
            (self.running_std[symbol]**2 * (n-1) + (price - old_mean) * (price - self.running_mean[symbol])) / n
        ) if n > 1 else 1.0

        return (price - self.running_mean[symbol]) / (self.running_std[symbol] + 1e-6)

    def on_trade(self, trade):
        """Callback for the Alpaca WebSocket stream."""
        symbol = trade.symbol
        price = trade.price

        # 1. Normalize current price (q)
        q = self._normalize(symbol, price)

        # 2. Calculate momentum (p)
        if self.last_prices[symbol] is not None:
            # Simplified p: (current_price - last_price) / dt
            # In real usage, use actual timestamp delta
            p_raw = price - self.last_prices[symbol]
            # Normalize p using a separate running stat or a fixed scale
            p = p_raw / (self.running_std[symbol] + 1e-6)

            # Add to buffer as (q, p) state
            self.buffer[symbol].append(torch.tensor([q, p], dtype=torch.float32))

        self.last_prices[symbol] = price

    def start_stream(self):
        """Starts the live data feed."""
        for symbol in self.symbols:
            self.stream.subscribe_trades(self.on_trade, symbol)

        print(f"Starting stream for {self.symbols}...")
        self.stream.run()

    def get_batch(self, symbol, batch_size=32):
        """Returns a mini-batch of states for training."""
        data = list(self.buffer[symbol])
        if len(data) < batch_size:
            return None

        # Sample randomly from buffer
        indices = np.random.choice(len(data), batch_size, replace=False)
        batch = torch.stack([data[i] for i in indices])
        return batch

if __name__ == "__main__":
    # To run this, you need real Alpaca keys
    API_KEY = "YOUR_API_KEY"
    API_SECRET = "YOUR_API_SECRET"

    pipeline = StockDataPipeline(API_KEY, API_SECRET, symbols=['AAPL', 'MSFT'])
    # pipeline.start_stream() # This would block
    print("Pipeline initialized.")
