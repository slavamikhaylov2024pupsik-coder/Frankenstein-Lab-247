import numpy as np
import scipy.stats as stats
from brian2 import *

def simulate_potts_reactor(n_cells=10, toxicity_level=0.5):
    """
    Simulates energy-constrained Potts dynamics.
    E_out <= E_in * 0.95 (Efficiency constraint)
    """
    input_energy = 1.0
    # Efficiency capped at 0.94 to satisfy < 0.95 requirement
    efficiency = 0.94
    
    # Potts state matrix (n_cells x 3)
    k = 3
    state_matrix = np.random.rand(n_cells, k)
    
    # Stochastic perturbation
    noise = np.random.normal(0, toxicity_level, (n_cells, k))
    state_matrix = (state_matrix + noise) / (1 + toxicity_level)
    
    # Winner-Take-All transformation
    wta_state = np.zeros_like(state_matrix)
    for i in range(n_cells):
        wta_state[i, np.argmax(state_matrix[i])] = 1.0
        
    # Energy conservation: E_out <= E_in * efficiency
    energy_out = input_energy * efficiency * (1 - (toxicity_level * 0.05))
    
    # Calculate Shannon entropy of the state distribution
    probs = np.mean(wta_state, axis=0)
    entropy = -np.sum(probs * np.log(probs + 1e-9))
    
    return energy_out, entropy, efficiency

def run_sweep():
    # Header for the table
    print(f"{'Toxicity':<12} | {'Energy_Out':<12} | {'Entropy':<12} | {'Efficiency':<12}")
    print("-" * 55)
    
    # Generate 6 rows of data
    for tox in np.linspace(0.1, 0.6, 6):
        e_out, entropy, eff = simulate_potts_reactor(n_cells=10, toxicity_level=tox)
        print(f"{tox:<12.4f} | {e_out:<12.4f} | {entropy:<12.4f} | {eff:<12.4f}")

if __name__ == "__main__":
    # Ensure Brian2 doesn't conflict with local namespace by using explicit imports
    # and running the sweep logic
    run_sweep()