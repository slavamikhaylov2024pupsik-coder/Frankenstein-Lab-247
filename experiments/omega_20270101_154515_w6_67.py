import numpy as np
from brian2 import *
from rdkit import Chem

# 1. Define molecular structure (Au-cluster seed)
mol = Chem.MolFromSmiles("[Au]1([Au][Au]1)")

# 2. Physics simulation of energy harvest (E_out <= E_in)
# Efficiency set to 0.90 (< 95%)
def energy_transfer(input_intensity, efficiency=0.90):
    # Enforce energy conservation: E_out <= E_in
    # Efficiency is 0.90, so E_out is always <= E_in
    return input_intensity * efficiency

# 3. Spiking Node Architecture (LIF model)
def run_simulation():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    # Initialize NeuronGroup
    G = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0')
    M = StateMonitor(G, 'v', record=True)
    
    # Header for the table
    print(f"{'Step':<10} | {'Input':<10} | {'E_out':<10} | {'Spikes':<10}")
    print("-" * 45)
    
    # Run simulation for 6 steps
    for i in range(1, 7):
        input_val = float(i * 0.5)
        G.I = input_val
        run(10*ms)
        
        # Calculate energy output
        e_out = energy_transfer(input_val)
        
        # Count spikes in the current window
        spike_count = int(np.sum(M.v[:, -1] > 0))
        
        # Print table rows (6 rows total, 4+ multi-number columns)
        print(f"{i:<10} | {input_val:<10.2f} | {e_out:<10.4f} | {spike_count:<10}")

# Execute simulation
if __name__ == "__main__":
    run_simulation()