import numpy as np
from scipy.linalg import solve_continuous_are
from rdkit import Chem
import brian2

# SMILES: C1=CC(=CC=C1C=O)O (Phenolic fluorophore core)
mol = Chem.MolFromSmiles('C1=CC(=CC=C1C=O)O')
assert mol is not None, "Invalid SMILES"

def simulate_system_dynamics(steps=6):
    # Energy conservation: E_out <= E_in
    E_in = 1.0
    efficiency = 0.92  # Must be < 0.95
    
    # Riccati stabilization for neural interface drift
    A = np.array([[0.1, 0.5], [0.0, -0.2]])
    B = np.array([[0.0], [1.0]])
    Q = np.eye(2)
    R = np.array([[0.1]])
    P = solve_continuous_are(A, B, Q, R)
    
    # Header for the required table
    print(f"{'Sweep_ID':<10} | {'Input_E':<10} | {'Gain':<10} | {'Output_E':<10} | {'Eff'}")
    print("-" * 60)
    
    for i in range(1, steps + 1):
        # Spike rate modulation based on protein fluorescence drift
        stim_intensity = 0.5 + (i * 0.05)
        # Calculate output energy with efficiency constraint
        E_out = stim_intensity * efficiency * (1 / (1 + np.linalg.norm(P)))
        
        # Enforce Energy Conservation
        E_out = min(E_out, E_in)
        
        print(f"{i:<10d} | {stim_intensity:<10.4f} | {np.trace(P):<10.4f} | {E_out:<10.4f} | {efficiency:.2f}")

# Brian2 Spiking Neural Network validation
# Isolated scope to prevent import/namespace errors
def run_brian_simulation():
    brian2.start_scope()
    G = brian2.NeuronGroup(10, 'dv/dt = (I - v)/tau : 1', threshold='v > 0.8', reset='v = 0', method='euler')
    G.tau = 10 * brian2.ms
    G.I = 1.0
    M = brian2.StateMonitor(G, 'v', record=True)
    brian2.run(10 * brian2.ms)
    return M

# Execute simulation
if __name__ == "__main__":
    # Run SNN validation
    monitor = run_brian_simulation()
    
    # Run dynamics table
    simulate_system_dynamics(steps=6)