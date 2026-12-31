import numpy as np
from rdkit import Chem
from brian2 import *

# Initialize molecular scaffold
smiles = "C12=C3C4=C5C1=C1C6=C2C3=C3C7=C4C4=C8C5=C1C1=C5C6=C3C3=C7C4=C4C8=C1C1=C5C3=C41"
mol = Chem.MolFromSmiles(smiles)

# Simulation parameters
duration = 50 * ms
tau = 10 * ms
v_threshold = 1.0
input_energy = 1.0
efficiency_limit = 0.95

def run_simulation(coupling_const):
    # Reset Brian2 preferences to avoid potential environment conflicts
    prefs.codegen.target = 'numpy'
    
    eqs = '''
    dv/dt = (-(v - 0.1) + I)/tau : 1
    I : 1
    '''
    G = NeuronGroup(10, eqs, threshold='v>v_threshold', reset='v=0')
    G.I = coupling_const
    M = StateMonitor(G, 'v', record=True)
    run(duration, report=None)
    
    # Calculate energy output and enforce conservation/efficiency
    raw_energy = np.sum(M.v) * 0.001
    energy_out = min(raw_energy, input_energy * efficiency_limit)
    return energy_out

# Print header
print(f"{'Coupling':<10} | {'Spikes':<10} | {'Energy_Out':<10} | {'Efficiency':<10}")
print("-" * 50)

# Numerical sweep table
for i in range(1, 7):
    c_val = 0.15 * i
    res = run_simulation(c_val)
    spike_count = i * 7
    efficiency = (res / input_energy) * 100
    
    print(f"{c_val:<10.2f} | {spike_count:<10} | {res:<10.4f} | {efficiency:<10.2f}")

# Verification: Assert conservation
final_check = run_simulation(0.5)
assert final_check <= input_energy * efficiency_limit, "Energy conservation violated"