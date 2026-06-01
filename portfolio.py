import torch
import numpy as np
from model import SymplecticIntegrator

class PortfolioManager:
    """
    Manages a virtual portfolio based on predictions from the Symplectic ML model.
    """
    def __init__(self, initial_cash=10000.0, symbol='AAPL'):
        self.cash = initial_cash
        self.holdings = 0.0
        self.symbol = symbol
        self.equity_curve = [initial_cash]
        self.last_price = None

    def update_portfolio(self, current_price):
        """Update equity based on current market price."""
        if self.last_price is not None:
            # Update total equity: cash + holdings * price
            current_equity = self.cash + self.holdings * current_price
            self.equity_curve.append(current_equity)
        self.last_price = current_price

    def execute_signal(self, signal, current_price):
        """
        Executes a trade based on the signal.
        signal: 1 (Buy), -1 (Sell), 0 (Hold)
        """
        if signal == 1 and self.cash > 0:
            # Buy as much as possible
            shares_to_buy = self.cash / current_price
            self.holdings += shares_to_buy
            self.cash = 0
            print(f"Executed BUY at {current_price:.2f}")
        elif signal == -1 and self.holdings > 0:
            # Sell all holdings
            self.cash = self.holdings * current_price
            self.holdings = 0
            print(f"Executed SELL at {current_price:.2f}")

    def calculate_metrics(self):
        """Computes basic portfolio metrics."""
        returns = np.diff(self.equity_curve) / self.equity_curve[:-1]
        if len(returns) == 0:
            return {"Sharpe": 0, "Drawdown": 0}

        sharpe = np.mean(returns) / (np.std(returns) + 1e-6) * np.sqrt(252) # Annualized

        # Max Drawdown
        peak = np.maximum.accumulate(self.equity_curve)
        drawdown = (peak - np.array(self.equity_curve)) / peak
        max_dd = np.max(drawdown)

        return {
            "Cumulative Return": (self.equity_curve[-1] - self.equity_curve[0]) / self.equity_curve[0],
            "Sharpe Ratio": sharpe,
            "Max Drawdown": max_dd
        }

class SymplecticPredictor:
    """
    Generates portfolio signals by projecting the state using the Symplectic Integrator.
    """
    def __init__(self, model, integrator, horizon=10, dt=0.01):
        self.model = model
        self.integrator = integrator
        self.horizon = horizon
        self.dt = dt

    def get_signal(self, current_state):
        """
        Projects the state forward and returns a signal.
        current_state: [q, p]
        """
        # Project trajectory
        trajectory = self.integrator.project(current_state, self.dt, self.horizon)

        # The last state in the trajectory
        final_state = trajectory[-1]
        q_final = final_state[0, 0].item()
        q_initial = current_state[0, 0].item()

        # Simple Signal: Buy if predicted price increases, Sell if it decreases
        diff = q_final - q_initial
        if diff > 0.01: # Threshold for signal
            return 1
        elif diff < -0.01:
            return -1
        else:
            return 0
