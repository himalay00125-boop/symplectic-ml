# Symplectic ML for Financial Data 📈

A self-learning machine learning system for stock market analysis based on **Symplectic Geometry** and **Hamiltonian Neural Networks (HNN)**.

## 🌟 Overview

Traditional time-series models often suffer from "drift" and fail to capture the underlying conservation laws of a system. **Symplectic ML** treats the financial market as a dynamical system. By learning a **Hamiltonian** $H(q, p)$—a scalar function representing the "energy" of the market—the system ensures that its predictions respect the symplectic structure of the state space, leading to more stable and physically consistent trajectories.

This system is **self-learning**, meaning it continuously updates its parameters in real-time as it ingests live data from the **Alpaca Markets API**.

## 🏗️ Architecture

The project is divided into five core modules:

- **`model.py`**: Implements the Hamiltonian Neural Network and a Symplectic (Leapfrog) Integrator.
- **`pipeline.py`**: Manages live WebSocket ingestion from Alpaca, handling normalization and streaming buffers.
- **`trainer.py`**: Implements the online learning loop using a Hamiltonian-preserving loss function.
- **`portfolio.py`**: Projects future states to generate trade signals and tracks virtual portfolio performance (Sharpe Ratio, Drawdown).
- **`main.py`**: The central orchestrator that ties the data feed, training, and execution together.

### Logic Flow
`Live Feed` $\rightarrow$ `Preprocessing` $\rightarrow$ `HNN Training` $\rightarrow$ `Symplectic Projection` $\rightarrow$ `Portfolio Signal` $\rightarrow$ `Execution`

## 🚀 Getting Started

### Prerequisites
- Python 3.11+
- An [Alpaca Markets](https://alpaca.markets/) account (Paper Trading API keys)

### Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/your-username/symplectic-ml.git
   cd symplectic-ml
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure API Keys**:
   Open `main.py` and replace the placeholders with your Alpaca keys:
   ```python
   API_KEY = "YOUR_API_KEY"
   API_SECRET = "YOUR_API_SECRET"
   ```

4. **Run the system**:
   ```bash
   python main.py
   ```

## 🛠️ Technical Details

### The Hamiltonian Approach
The model learns a function $H(q, p)$ such that the dynamics follow Hamilton's equations:
$$\frac{dq}{dt} = \frac{\partial H}{\partial p}, \quad \frac{dp}{dt} = -\frac{\partial H}{\partial q}$$

By using a **Symplectic Integrator**, we ensure that the phase-space volume is preserved, which prevents the artificial damping or explosion of predictions often seen in standard RNNs or LSTMs.

## 📁 Project Structure
```text
.
├── model.py        # HNN & Symplectic Integrator
├── pipeline.py     # Data Ingestion & Preprocessing
├── trainer.py      # Online Learning Loop
├── portfolio.py    # Prediction & Portfolio Management
├── main.py         # Orchestrator
├── tests.py        # Verification Suite
└── requirements.txt # Dependencies
```

## ⚠️ Disclaimer
*This software is for educational and research purposes only. Trading stocks involves significant risk of loss. The authors are not responsible for any financial losses incurred using this system.*
