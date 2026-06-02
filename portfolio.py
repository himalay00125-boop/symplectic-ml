import torch
import numpy as np
import MetaTrader5 as mt5
from model import SymplecticIntegrator

class PortfolioManager:
    """
    Manages a real portfolio in MetaTrader 5 with dynamic risk management.
    """
    def __init__(self, symbol='XAUUSD', risk_percent=0.02, reward_risk_ratio=2.8):
        self.symbol = symbol
        self.risk_percent = risk_percent
        self.reward_risk_ratio = reward_risk_ratio
        self.equity_curve = []
        self.last_price = None

    def update_portfolio(self, current_price):
        """Update equity based on real MT5 account data."""
        account_info = mt5.account_info()
        if account_info is not None:
            equity = account_info.equity
            self.equity_curve.append(equity)
            self.last_price = current_price
        else:
            print("Error fetching account info from MT5")

    def execute_signal(self, signal, current_price, predicted_move_price):
        """
        Executes a real trade in MT5 with dynamic lot sizing based on risk.
        signal: 1 (Buy), -1 (Sell), 0 (Hold)
        predicted_move_price: The expected price change predicted by the model.
        """
        if signal == 0:
            return

        # 1. Calculate SL and TP based on the 2.8 ratio
        # Target (TP) is the predicted move. SL is TP / ratio.
        tp_distance = abs(predicted_move_price)
        sl_distance = tp_distance / self.reward_risk_ratio

        if sl_distance == 0:
            return

        # 2. Calculate Dynamic Lot Size
        lot_size = self._calculate_dynamic_lot(sl_distance)
        if lot_size == 0:
            return

        # Check current position
        position = mt5.positions_get(symbol=self.symbol)

        if signal == 1:  # BUY SIGNAL
            if position and position[0].type == mt5.POSITION_TYPE_SELL:
                self._close_position(position[0])

            if not position or position[0].type != mt5.POSITION_TYPE_BUY:
                sl = current_price - sl_distance
                tp = current_price + tp_distance
                self._send_order(mt5.ORDER_TYPE_BUY, lot_size, sl, tp)

        elif signal == -1:  # SELL SIGNAL
            if position and position[0].type == mt5.POSITION_TYPE_BUY:
                self._close_position(position[0])

            if not position or position[0].type != mt5.POSITION_TYPE_SELL:
                sl = current_price + sl_distance
                tp = current_price - tp_distance
                self._send_order(mt5.ORDER_TYPE_SELL, lot_size, sl, tp)

    def _calculate_dynamic_lot(self, sl_distance):
        """Calculates lot size to risk exactly X% of account balance."""
        account_info = mt5.account_info()
        if account_info is None:
            return 0

        balance = account_info.balance
        risk_amount = balance * self.risk_percent

        # Get symbol info for tick value (value of 1 lot for 1 point move)
        symbol_info = mt5.symbol_info(self.symbol)
        if symbol_info is None:
            return 0

        # Lot calculation: Lot = Risk / (SL_distance * Tick_Value * Contract_Size)
        # For XAUUSD, we use the point value.
        point_value = symbol_info.trade_tick_value
        tick_size = symbol_info.trade_tick_size

        # Normalize sl_distance to ticks
        sl_ticks = sl_distance / tick_size

        # Risk per lot = sl_ticks * point_value
        risk_per_lot = sl_ticks * point_value

        if risk_per_lot == 0:
            return 0

        lot = risk_amount / risk_per_lot

        # Clamp to broker limits
        lot = max(symbol_info.volume_min, min(symbol_info.volume_max, lot))
        # Round to nearest allowed step
        lot = round(lot / symbol_info.volume_step) * symbol_info.volume_step

        return lot

    def _send_order(self, order_type, lot_size, sl, tp):
        """Helper to send a market order with SL and TP."""
        tick = mt5.symbol_info_tick(self.symbol)
        price = tick.ask if order_type == mt5.ORDER_TYPE_BUY else tick.bid

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": self.symbol,
            "volume": lot_size,
            "type": order_type,
            "price": price,
            "sl": sl,
            "tp": tp,
            "magic": 123456,
            "comment": f"Symplectic ML Risk {self.risk_percent*100}%",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        result = mt5.order_send(request)
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            print(f"Trade Execution Failed: {result.comment} (Retcode: {result.retcode})")
        else:
            action = "BUY" if order_type == mt5.ORDER_TYPE_BUY else "SELL"
            print(f"Executed {action} | Lot: {lot_size:.2f} | SL: {sl:.2f} | TP: {tp:.2f}")

    def _close_position(self, position):
        """Helper to close an existing position."""
        tick = mt5.symbol_info_tick(self.symbol)
        order_type = mt5.ORDER_TYPE_SELL if position.type == mt5.POSITION_TYPE_BUY else mt5.ORDER_TYPE_BUY
        price = tick.bid if order_type == mt5.ORDER_TYPE_SELL else tick.ask

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": self.symbol,
            "volume": position.volume,
            "type": order_type,
            "position": position.ticket,
            "price": price,
            "magic": 123456,
            "comment": "Closing Position",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        result = mt5.order_send(request)
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            print(f"Failed to close position {position.ticket}: {result.comment}")
        else:
            print(f"Closed position {position.ticket}")

    def calculate_metrics(self):
        """Computes basic portfolio metrics from real equity curve."""
        if len(self.equity_curve) < 2:
            return {"Cumulative Return": 0, "Sharpe Ratio": 0, "Max Drawdown": 0}

        equity = np.array(self.equity_curve)
        returns = np.diff(equity) / equity[:-1]

        sharpe = np.mean(returns) / (np.std(returns) + 1e-6) * np.sqrt(252)

        peak = np.maximum.accumulate(equity)
        drawdown = (peak - equity) / peak
        max_dd = np.max(drawdown)

        return {
            "Cumulative Return": (equity[-1] - equity[0]) / equity[0],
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
        Projects the state forward and returns a signal and the predicted move.
        Returns: (signal, predicted_diff)
        """
        trajectory = self.integrator.project(current_state, self.dt, self.horizon)
        final_state = trajectory[-1]
        q_final = final_state[0, 0].item()
        q_initial = current_state[0, 0].item()

        diff = q_final - q_initial
        if diff > 0.01:
            return 1, diff
        elif diff < -0.01:
            return -1, diff
        else:
            return 0, 0.0
