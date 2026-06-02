import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import torch
from collections import deque

class StockDataPipeline:
    """
    Handles live financial data ingestion via MetaTrader 5 (MT5) and pre-processes it
    for the Symplectic ML model.
    """
    def __init__(self, symbol='XAUUSD'):
        self.symbol = symbol

        # Initialize MT5 connection
        if not mt5.initialize():
            print("MT5 initialize() failed, error code =", mt5.last_error())
            raise RuntimeError("Could not initialize MetaTrader 5. Make sure the terminal is running.")

        # Ensure symbol is available in Market Watch
        if not mt5.symbol_select(self.symbol, True):
            print(f"Failed to select {self.symbol}")
            raise RuntimeError(f"Symbol {self.symbol} not found in MT5.")

        # State for normalization
        self.running_mean = 0.0
        self.running_std = 1.0
        self.count = 0

        # Buffer for online learning: stores (q, p) pairs
        # q = normalized price, p = normalized momentum
        self.buffer = deque(maxlen=1000)
        self.last_price = None

    def _normalize(self, price):
        """Update running stats and return z-score normalized price."""
        self.count += 1
        n = self.count

        old_mean = self.running_mean
        self.running_mean += (price - old_mean) / n

        # Using a simple running std update (Welford's approximation)
        self.running_std = np.sqrt(
            (self.running_std**2 * (n-1) + (price - old_mean) * (price - self.running_mean)) / n
        ) if n > 1 else 1.0

        return (price - self.running_mean) / (self.running_std + 1e-6)

    def update(self):
        """
        Polls MT5 for the latest tick and updates the phase space buffer.
        Returns True if a new tick was processed, False otherwise.
        """
        tick = mt5.symbol_info_tick(self.symbol)
        if tick is None:
            return False

        price = tick.bid # Use Bid price for position q

        # 1. Normalize current price (q)
        q = self._normalize(price)

        # 2. Calculate momentum (p)
        if self.last_price is not None:
            # p = (q_t - q_{t-1}) / dt. Since we poll, dt is effectively 1 tick.
            p_raw = price - self.last_price
            p = p_raw / (self.running_std + 1e-6)

            # Add to buffer as (q, p) state
            self.buffer.append(torch.tensor([q, p], dtype=torch.float32))

        self.last_price = price
        return True

    def get_last_price(self, symbol=None):
        """Returns the most recent price received."""
        return self.last_price

    def get_batch(self, batch_size=32):
        """Returns a mini-batch of states for training."""
        if len(self.buffer) < batch_size:
            return None

        # Sample randomly from buffer
        data = list(self.buffer)
        indices = np.random.choice(len(data), batch_size, replace=False)
        batch = torch.stack([data[i] for i in indices])
        return batch

    def shutdown(self):
        """Closes the MT5 connection."""
        mt5.shutdown()

if __name__ == "__main__":
    try:
        pipeline = StockDataPipeline(symbol='XAUUSD')
        print("MT5 Pipeline initialized. Polling for ticks...")
        for _ in range(10):
            if pipeline.update():
                print(f"New tick received: {pipeline.get_last_price()}")
            time.sleep(1)
    except Exception as e:
        print(f"Error: {e}")
    finally:
        mt5.shutdown()
