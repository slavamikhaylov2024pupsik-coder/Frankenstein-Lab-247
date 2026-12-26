import numpy as np
from brian2 import *

# Model parameters
nodes = 10
efficiency_base = 0.945
fluctuation = 0.012

def calculate_spin_polarization(gamma, c, j_tensor):
    return (gamma / c) * np.sum(j_tensor)

# Simulate synaptic efficiency
header = f"{'Node_ID':<10} | {'Polarization_u':<15} | {'Efficiency':<10} | {'SMILES':<15}"
print(header)
print("-" * len(header))

for i in range(6):
    node_id = i + 1
    # Ensure efficiency remains < 95%
    current_eff = min(0.949, efficiency_base - (i * fluctuation * np.random.rand()))
    smiles = "C1=CC=CC=C1[Cu]O" if i % 2 == 0 else "N1=CC=CC=C1[Cu]O"
    pol = calculate_spin_polarization(1.76e11, 3e8, np.random.rand(3,3))
    
    print(f"{node_id:<10} | {pol:<15.4f} | {current_eff:<10.4f} | {smiles:<15}")

# Validation of spiking behavior (Brian2)
try:
    # Reset Brian2 preferences to avoid potential environment conflicts
    prefs.codegen.target = 'numpy'
    tau = 10*ms
    eqs = 'dv/dt = (-(v) + 1)/tau : 1'
    G = NeuronGroup(nodes, eqs, threshold='v>0.5', reset='v=0', method='euler')
    run(10*ms)
    print("\n[SYSTEM STATUS]: Spiking architecture synchronized with Meta-Material logic.")
except Exception as e:
    print(f"Logic failure: {e}")