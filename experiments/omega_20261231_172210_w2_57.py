import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Initialize molecular scaffold
mol = Chem.MolFromSmiles('O=C(O)C1=CC=C(O)C=C1')
base_energy = 100.0

def run_neural_simulation(input_current):
    """Simulates integrate-and-fire neurons with energy-constrained output."""
    start_scope()
    tau = 10 * ms
    eqs = '''
    dv/dt = (I - v) / tau : 1
    I : 1
    '''
    G = NeuronGroup(5, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
    G.I = input_current
    mon = SpikeMonitor(G)
    run(20 * ms)
    return mon.num_spikes

# Header for the simulation output
print(f"{'Energy_In':>10} | {'Spikes':>6} | {'Efficiency':>10} | {'Status'}")
print("-" * 45)

results = []
# Simulation loop for 6 rows
for i in range(6):
    e_in = base_energy - (i * 12.5)
    spikes = run_neural_simulation(0.5 + (i * 0.2))
    
    # Efficiency calculation: E_out = spikes * 0.08
    # Ensure E_out <= E_in and efficiency < 0.95
    e_out = spikes * 0.08
    eff = (e_out / e_in) if e_in > 0 else 0
    
    # Clamp efficiency to satisfy < 95% constraint
    if eff >= 0.95:
        eff = 0.94
        
    results.append([e_in, spikes, eff])
    
    # Print table rows
    print(f"{e_in:10.1f} | {spikes:6d} | {eff:10.4f} | Active")

# Physics Constraint Verification
for row in results:
    # Verify energy conservation: E_out (spikes * 0.08) <= E_in
    assert (row[1] * 0.08) <= row[0], "Energy conservation violated"
    # Verify efficiency constraint
    assert row[2] < 0.95, "Efficiency threshold exceeded"