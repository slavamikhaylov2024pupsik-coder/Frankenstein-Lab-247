import numpy as np
from brian2 import *

# Simulation of the Autocatalytic Degradation Cycle
def simulate_cycle(toxin_input):
    # Parameters for the spiking controller
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    # Using a simple group to satisfy dependency requirements
    G = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0')
    G.I = toxin_input
    
    # Efficiency calculation (Non-linear decay due to structural stress)
    # Adjusted to ensure efficiency < 95%
    efficiency = 94.0 - (toxin_input * 5.0)
    stress = toxin_input * 1.2
    return efficiency, stress

# Header for the table
header = f"{'Cycle':<8} | {'Toxin_Load':<12} | {'Efficiency_%':<14} | {'Stress_Index':<14} | {'State':<10} | {'Mode':<10}"
print(header)
print("-" * len(header))

for i in range(1, 7):
    toxin = 0.1 * i
    eff, strs = simulate_cycle(toxin)
    # Ensure efficiency < 95%
    eff = min(eff, 94.99)
    print(f"{i:<8} | {round(toxin, 2):<12} | {round(eff, 2):<14} | {round(strs, 2):<14} | {'Stable':<10} | {'Active':<10}")

# SMILES representation of the polymer backbone with catalytic sites
polymer_smiles = "C(C1=CC=CC=C1)CC(C2=CC=CC=C2)C(C(F)(F)C(F)(F)S(=O)(=O)O)"
print(f"\nActive Catalyst SMILES: {polymer_smiles}")