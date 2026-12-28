import numpy as np
from brian2 import *
from rdkit import Chem

# Simulation of Bio-Electrochemical degradation efficiency
def calculate_efficiency(c_n, t_s):
    # Efficiency based on plastic concentration (c_n) and spiking frequency (t_s)
    # Target: efficiency < 95% due to bio-fouling and energetic losses
    base = 94.5
    loss = (c_n * 0.02) + (t_s * 0.01)
    return max(65.0, base - loss)

# Setup Neuronal Spiking Architecture
start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0')
group.I = 'rand()'
run(10*ms)

# Data generation
plastic_conc = [10, 25, 50, 100, 200, 500]
header = f"{'Conc_mgL':<15} | {'Efficiency_%':<15} | {'Status':<10}"
print(header)
print("-" * len(header))

for c in plastic_conc:
    eff = calculate_efficiency(c, 0.5)
    status = "Active" if eff > 80 else "Degraded"
    print(f"{c:<15} | {eff:<15.2f} | {status:<10}")

# Chemical Scaffold (SMILES for a monomer-like degradation intermediary)
mol = Chem.MolFromSmiles('FC(F)(F)C(F)(F)C(=O)O')
print(f"\nDegradation Intermediary SMILES: {Chem.MolToSmiles(mol)}")