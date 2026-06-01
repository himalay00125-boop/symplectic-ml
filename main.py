import torch
import time
import threading
from model import HamiltonianNeuralNetwork, SymplecticIntegrator
from pipeline import StockDataPipeline
from trainer import SymplecticTrainer
from portfolio import PortfolioManager, SymplecticPredictor

# Configuration
API_KEY = "YOUR_API_KEY"
API_SECRET = "YOUR_API_SECRET"
SYMBOL = "AAPL"
HORIZON = 10
DT = 0.01

def main():
    # 1. Initialize components
    print("Initializing Symplectic ML System...")
    model = HamiltonianNeuralNetwork(input_dim=2)
    integrator = SymplecticIntegrator(model)
    pipeline = StockDataPipeline(API_KEY, API_SECRET, symbols=[SYMBOL])
    trainer = SymplecticTrainer(model)
    portfolio = PortfolioManager(symbol=SYMBOL)
    predictor = SymplecticPredictor(model, integrator, horizon=HORIZON, dt=DT)

    # 2. Define the streaming loop
    def data_processing_loop():
        print("Entering processing loop...")
        while True:
            # Check if we have enough data to train/predict
            # Since start_stream is blocking, we rely on the callbacks
            # inside pipeline.on_trade to fill the buffer.

            # Try to perform an online update
            loss = trainer.update_online(pipeline, SYMBOL)
            if loss:
                print(f"Online Update - Loss: {loss:.6f}")

            # Try to generate a prediction and update portfolio
            # We need the most recent state for prediction
            if len(pipeline.buffer[SYMBOL]) > 0:
                current_state = pipeline.buffer[SYMBOL][-1].unsqueeze(0)

                # Get a trade signal
                signal = predictor.get_signal(current_state)

                # We need the current real price for execution
                # In a real app, this is passed from the on_trade callback
                # Here we simulate it by using a mock price or tracking it.
                current_price = 150.0 # Mock price for demonstration

                portfolio.update_portfolio(current_price)
                portfolio.execute_signal(signal, current_price)

            time.sleep(1) # Update every second

    # 3. Start the data stream in a separate thread
    stream_thread = threading.Thread(target=pipeline.start_stream, daemon=True)
    stream_thread.start()

    # 4. Run the processing loop
    try:
        data_processing_loop()
    except KeyboardInterrupt:
        print("Stopping system...")

if __name__ == "__main__":
    main()
