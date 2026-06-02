import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np
from collections import deque

class SymplecticDashboard:
    """
    Real-time visualization dashboard for the Symplectic ML system.
    Displays the Phase Space, Equity Curve, and Training Loss.
    """
    def __init__(self, symbol='XAUUSD'):
        self.symbol = symbol

        # Data buffers for plotting
        self.q_history = deque(maxlen=200) # Price
        self.p_history = deque(maxlen=200) # Momentum
        self.equity_history = deque(maxlen=200)
        self.loss_history = deque(maxlen=200)
        self.signal_history = deque(maxlen=200)

        # Setup the figure
        self.fig = plt.figure(figsize=(15, 5))
        self.fig.suptitle(f"Symplectic ML Real-Time Dashboard: {self.symbol}", fontsize=16)

        # 1. Phase Space Plot (q vs p)
        self.ax_phase = self.fig.add_subplot(131)
        self.ax_phase.set_title("Phase Space (Symplectic Flow)")
        self.ax_phase.set_xlabel("Normalized Price (q)")
        self.ax_phase.set_ylabel("Normalized Momentum (p)")
        self.phase_line, = self.ax_phase.plot([], [], 'b-', alpha=0.6)
        self.phase_dot, = self.ax_phase.plot([], [], 'ro')
        self.ax_phase.grid(True)

        # 2. Equity Curve
        self.ax_equity = self.fig.add_subplot(132)
        self.ax_equity.set_title("Portfolio Equity")
        self.ax_equity.set_xlabel("Ticks")
        self.ax_equity.set_ylabel("Equity")
        self.equity_line, = self.ax_equity.plot([], [], 'g-')
        self.ax_equity.grid(True)

        # 3. Loss Curve
        self.ax_loss = self.fig.add_subplot(133)
        self.ax_loss.set_title("Online Learning Loss")
        self.ax_loss.set_xlabel("Ticks")
        self.ax_loss.set_ylabel("MSE Loss")
        self.loss_line, = self.ax_loss.plot([], [], 'r-')
        self.ax_loss.grid(True)

    def update_data(self, q, p, equity, loss, signal):
        """Push new data points to the buffers."""
        self.q_history.append(q)
        self.p_history.append(p)
        self.equity_history.append(equity)
        self.loss_history.append(loss)
        self.signal_history.append(signal)

    def animate(self, frame):
        """Animation function called by FuncAnimation."""
        # Update Phase Space
        if len(self.q_history) > 0:
            self.phase_line.set_data(list(self.q_history), list(self.p_history))
            self.phase_dot.set_data([self.q_history[-1]], [self.p_history[-1]])

            # Auto-scale axis
            self.ax_phase.set_xlim(min(self.q_history)-0.1, max(self.q_history)+0.1)
            self.ax_phase.set_ylim(min(self.p_history)-0.1, max(self.p_history)+0.1)

        # Update Equity
        if len(self.equity_history) > 0:
            self.equity_line.set_data(range(len(self.equity_history)), list(self.equity_history))
            self.ax_equity.set_xlim(0, 200)
            self.ax_equity.set_ylim(min(self.equity_history)*0.99, max(self.equity_history)*1.01)

        # Update Loss
        if len(self.loss_history) > 0:
            self.loss_line.set_data(range(len(self.loss_history)), list(self.loss_history))
            self.ax_loss.set_xlim(0, 200)
            self.ax_loss.set_ylim(0, max(self.loss_history)*1.1 if self.loss_history else 1.0)

        return self.phase_line, self.phase_dot, self.equity_line, self.loss_line

    def show(self):
        """Start the animation loop."""
        ani = FuncAnimation(self.fig, self.animate, interval=100, cache_frame_data=False)
        plt.tight_layout()
        plt.show()
