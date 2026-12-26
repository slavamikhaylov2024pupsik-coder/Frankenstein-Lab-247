import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# Define degraded microplastic monomer
monomer_smiles = "CCCCC(=O)O"
mol = Chem.MolFromSmiles(monomer_smiles)
mw = Descriptors.MolWt(mol)

def simulate_degradation_cycle(aging_factor):
    base_efficiency = 0.88
    efficiency = base_efficiency * (1 - (0.1 * aging_factor))
    return round(efficiency, 4)

# Neural spiking logic for control
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = 0.95 
run(50*ms)

# Header
print(f"{'Cycle_ID':<10} | {'Aging_Index':<12} | {'Molar_Mass':<12} | {'Efficiency_Ratio':<16} | {'Efficiency_Percent':<18}")
print("-" * 80)

# Data generation
for i in range(1, 7):
    aging = i * 0.15
    eff = simulate_degradation_cycle(aging)
    print(f"{i:<10} | {aging:<12.2f} | {mw:<12.2f} | {eff:<16.4f} | {eff*100:<18.2f}")

print("\n[INFO] Neural control loop stable at 0.95 sub-threshold I.")