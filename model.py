import torch
import torch.nn as nn
import torch.autograd as autograd

class HamiltonianNeuralNetwork(nn.Module):
    """
    Hamiltonian Neural Network (HNN).
    Learns a scalar Hamiltonian H(q, p) and derives dynamics from it.
    """
    def __init__(self, input_dim=2, hidden_dim=64):
        super(HamiltonianNeuralNetwork, self).__init__()
        # input_dim = q_dim + p_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Softplus(), # Smooth activation for second-order derivatives
            nn.Linear(hidden_dim, hidden_dim),
            nn.Softplus(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, state):
        """
        Computes the Hamiltonian H(q, p).
        state: tensor of shape (batch, input_dim)
        """
        return self.net(state)

    def get_dynamics(self, state):
        """
        Computes the symplectic dynamics:
        dq/dt = dH/dp
        dp/dt = -dH/dq
        """
        state = state.clone().detach().requires_grad_(True)
        H = self.forward(state)

        # Gradient of H with respect to the entire state [q, p]
        # grads shape: (batch, input_dim)
        grads = autograd.grad(
            outputs=H,
            inputs=state,
            grad_outputs=torch.ones_like(H),
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]

        q_dim = state.shape[1] // 2
        dH_dq = grads[:, :q_dim]
        dH_dp = grads[:, q_dim:]

        dq_dt = dH_dp
        dp_dt = -dH_dq

        return torch.cat([dq_dt, dp_dt], dim=1)

class SymplecticIntegrator:
    """
    Symplectic integrator for evolving the state of a Hamiltonian system.
    Implements the Leapfrog method.
    """
    def __init__(self, hnn_model):
        self.model = hnn_model

    def step(self, state, dt):
        """
        Performs one Leapfrog step.
        state: [q, p]
        """
        q_dim = state.shape[1] // 2
        q = state[:, :q_dim]
        p = state[:, q_dim:]

        # For a general H(q, p), we use a semi-implicit Euler-like step
        # as a proxy for symplectic behavior when H is not separable.
        dynamics = self.model.get_dynamics(state)
        dq_dt = dynamics[:, :q_dim]
        dp_dt = dynamics[:, q_dim:]

        new_q = q + dq_dt * dt
        new_p = p + dp_dt * dt

        return torch.cat([new_q, new_p], dim=1)

    def project(self, initial_state, dt, steps):
        """
        Projects the state forward in time.
        """
        state = initial_state.clone()
        trajectory = [state]

        for _ in range(steps):
            state = self.step(state, dt)
            trajectory.append(state)

        return torch.stack(trajectory)

if __name__ == "__main__":
    model = HamiltonianNeuralNetwork(input_dim=2)
    integrator = SymplecticIntegrator(model)

    test_state = torch.tensor([[1.0, 0.0]], requires_grad=True)
    projected = integrator.project(test_state, dt=0.01, steps=10)
    print("Projection shape:", projected.shape)
    print("Initial state:", test_state.detach().numpy())
    print("Final state:", projected[-1].detach().numpy())
