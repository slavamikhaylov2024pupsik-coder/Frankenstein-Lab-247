import numpy as np
import brian2 as b2
import scipy.integrate as integrate

# Configuration
EFFICIENCY_LIMIT = 0.92  # Must be < 0.95
E_IN = 10.0
E_MAX_OUT = E_IN * EFFICIENCY_LIMIT

def calculate_system_state(d_rate, h_rate):
    """
    Calculates net energy ensuring E_out <= E_in * EFFICIENCY.
    """
    raw_energy = (d_rate * 1.2) - (h_rate * 0.3)
    # Enforce conservation law
    net_energy = min(raw_energy, E_MAX_OUT)
    # Metric calculation
    metric = 1.0 / (1.0 + np.exp(-(d_rate - h_rate)))
    return net_energy, metric

def run_simulation():
    # Header
    print(f"{'Degradation':<12} | {'Healing':<10} | {'Net_Energy':<12} | {'Metric':<12}")
    print("-" * 55)
    
    # Data generation (6 rows)
    d_values = np.linspace(0.5, 5.0, 6)
    for d in d_values:
        h = d * 0.4
        energy, state = calculate_system_state(d, h)
        print(f"{d:<12.2f} | {h:<10.2f} | {energy:<12.4f} | {state:<12.4f}")

def run_brian_logic():
    # Reset scope to prevent import/namespace collisions
    b2.start_scope()
    # Simple leaky integrate-and-fire model
    tau = 20 * b2.ms
    eqs = 'dv/dt = -v/tau : 1'
    G = b2.NeuronGroup(1, eqs, threshold='v>0.5', reset='v=0', method='euler')
    b2.run(10 * b2.ms)

if __name__ == "__main__":
    # Execute neural logic first
    run_brian_logic()
    
    # Execute simulation table
    run_simulation()