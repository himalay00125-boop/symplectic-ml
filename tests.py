import torch
import numpy as np
from model import HamiltonianNeuralNetwork, SymplecticIntegrator
from trainer import SymplecticTrainer

def test_symplectic_integrator():
    """
    Test if the integrator preserves the energy of a Harmonic Oscillator.
    H = 0.5 * (p^2 + q^2)
    Exact solution: q(t) = cos(t), p(t) = -sin(t)
    """
    print("Testing Symplectic Integrator...")
    # For a Harmonic Oscillator, H = 0.5(p^2 + q^2)
    # We create a dummy HNN that mimics this function
    class HarmonicHNN(HamiltonianNeuralNetwork):
        def forward(self, state):
            q = state[:, 0]
            p = state[:, 1]
            return 0.5 * (p**2 + q**2).unsqueeze(1)

    model = HarmonicHNN(input_dim=2)
    integrator = SymplecticIntegrator(model)

    initial_state = torch.tensor([[1.0, 0.0]]) # q=1, p=0
    dt = 0.01
    steps = 100
    trajectory = integrator.project(initial_state, dt, steps)

    # Check energy conservation: H = 0.5(p^2 + q^2) should be ~0.5
    energies = []
    for s in trajectory:
        q, p = s[0, 0], s[0, 1]
        energies.append(0.5 * (p**2 + q**2).item())

    energy_drift = np.abs(np.array(energies) - 0.5).max()
    print(f"Max Energy Drift: {energy_drift:.6f}")
    assert energy_drift < 0.1, "Energy drift too high!"
    print("Symplectic Integrator Test Passed!")

def test_online_learner():
    """
    Test if the HNN can learn a simple symplectic system from synthetic data.
    """
    print("\nTesting Online Learner...")
    model = HamiltonianNeuralNetwork(input_dim=2)
    trainer = SymplecticTrainer(model)

    # Synthetic data: Harmonic Oscillator dynamics
    # dq/dt = p, dp/dt = -q
    q = np.linspace(0, 2*np.pi, 100)
    p = -np.sin(q)

    # Create a batch of states from the synthetic data
    data = np.stack([q, p], axis=1)
    indices = np.random.choice(len(data), 32, replace=False)
    states = torch.tensor(data[indices], dtype=torch.float32)
    # True dynamics: [p, -q]
    next_states = states + torch.cat([states[:, [1]], -states[:, [0]]], dim=1) * 0.01


    loss = trainer.train_step(states, next_states, dt=0.01)
    print(f"Initial Loss: {loss:.6f}")

    # Train for a few iterations
    initial_loss = loss
    for i in range(10):
        loss = trainer.train_step(states, next_states, dt=0.01)

    print(f"Loss after 10 steps: {loss:.6f}")
    assert loss < initial_loss, "Loss did not decrease!"
    print("Online Learner Test Passed!")


if __name__ == "__main__":
    test_symplectic_integrator()
    test_online_learner()
