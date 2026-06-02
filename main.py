import torch
import time
import threading
from model import HamiltonianNeuralNetwork, SymplecticIntegrator
from pipeline import StockDataPipeline
from trainer import SymplecticTrainer
from portfolio import PortfolioManager, SymplecticPredictor
from dashboard import SymplecticDashboard

# Configuration
SYMBOL = "XAUUSD"
HORIZON = 10
DT = 0.01

def main():
    # 1. Initialize components
    print("Initializing Symplectic ML System (MT5 Mode)...")
    try:
        pipeline = StockDataPipeline(symbol=SYMBOL)
    except RuntimeError as e:
        print(f"Initialization Error: {e}")
        print("Make sure MT5 Terminal is open and logged into your broker.")
        return

    model = HamiltonianNeuralNetwork(input_dim=2)
    integrator = SymplecticIntegrator(model)
    trainer = SymplecticTrainer(model)
    portfolio = PortfolioManager(symbol=SYMBOL)
    predictor = SymplecticPredictor(model, integrator, horizon=HORIZON, dt=DT)

    # Initialize the Dashboard
    dashboard = SymplecticDashboard(symbol=SYMBOL)

    # 2. Define the processing loop (to run in background)
    def data_processing_loop():
        print("Background processing loop started...")
        tick_count = 0
        while True:
            tick_count += 1

            # Heartbeat every 10 seconds
            if tick_count % 10 == 0:
                buffer_size = len(pipeline.buffer)
                print(f"Heartbeat: System alive. Buffer size: {buffer_size} samples.")

            # Poll MT5 for the latest tick and update buffer
            if pipeline.update():
                pass

            # Try to perform an online update
            loss = trainer.update_online(pipeline, SYMBOL)

            # Try to generate a prediction and update portfolio
            signal = 0
            equity = portfolio.equity_curve[-1] if portfolio.equity_curve else 10000.0

            if len(pipeline.buffer) > 0:
                current_state = pipeline.buffer[-1].unsqueeze(0)
                # Predictor now returns (signal, diff)
                signal, diff = predictor.get_signal(current_state)

                current_price = pipeline.get_last_price()
                if current_price is not None:
                    # Convert normalized diff back to actual price distance
                    predicted_move_price = diff * pipeline.running_std

                    portfolio.update_portfolio(current_price)
                    portfolio.execute_signal(signal, current_price, predicted_move_price)
                    equity = portfolio.equity_curve[-1]

            # Update the dashboard buffers
            if len(pipeline.buffer) > 0:
                q, p = pipeline.buffer[-1][0].item(), pipeline.buffer[-1][1].item()
                dashboard.update_data(
                    q=q,
                    p=p,
                    equity=equity,
                    loss=loss if loss is not None else 0.0,
                    signal=signal
                )

            time.sleep(0.1)

    # 3. Start the processing loop in a separate thread
    proc_thread = threading.Thread(target=data_processing_loop, daemon=True)
    proc_thread.start()

    # 4. Run the Dashboard in the main thread (since plt.show() is blocking)
    print("Launching Dashboard... Close the window to stop the system.")
    try:
        dashboard.show()
    except KeyboardInterrupt:
        print("Stopping system...")
    finally:
        pipeline.shutdown()

if __name__ == "__main__":
    main()
