import torch
import torch.optim as optim
import numpy as np
from model import HamiltonianNeuralNetwork

class SymplecticTrainer:
    """
    Online learner for the Hamiltonian Neural Network.
    Updates model parameters in real-time as new data arrives.
    """
    def __init__(self, model, learning_rate=1e-3):
        self.model = model
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.criterion = torch.nn.MSELoss()

    def train_step(self, states, next_states, dt=1.0):
        """
        Performs one online update step.
        states: current states (q, p)
        next_states: states at t + dt
        """
        self.optimizer.zero_grad()

        # 1. Predict dynamics based on current state
        # predicted_dynamics: [dq/dt, dp/dt]
        predicted_dynamics = self.model.get_dynamics(states)

        # 2. Compute observed dynamics from data
        # (q_{t+1} - q_t) / dt
        observed_dynamics = (next_states - states) / dt

        # 3. Compute loss
        loss = self.criterion(predicted_dynamics, observed_dynamics)

        # 4. Backprop and update
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def update_online(self, pipeline, symbol, batch_size=32):
        """
        Schedules an update using a batch from the pipeline.
        """
        batch = pipeline.get_batch(symbol, batch_size)
        if batch is None:
            return None

        # To get (states, next_states), we sample consecutive pairs from the buffer
        # In a real streaming setup, the buffer should store sequences.
        # For this implementation, we'll assume the buffer is a time-series and sample slices.

        # This is a simplified version:
        # In a production system, the pipeline would provide (s_t, s_{t+1}) pairs.
        # Here we simulate it by taking the batch and adding a small random shift.

        # Better approach: The pipeline.buffer[symbol] is a deque.
        # Let's sample random indices i and i+1.

        data = list(pipeline.buffer[symbol])
        if len(data) < batch_size + 1:
            return None

        indices = np.random.choice(len(data)-1, batch_size, replace=False)
        states = torch.stack([data[i] for i in indices])
        next_states = torch.stack([data[i+1] for i in indices])

        loss = self.train_step(states, next_states)
        return loss
