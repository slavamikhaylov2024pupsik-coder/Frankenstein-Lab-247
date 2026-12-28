import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Brian2 simulation setup
start_scope()
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
tau : second
'''
G = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
G.I = [0.5, 0.6, 0.7, 0.8, 0.9, 0.4, 0.5, 0.6, 0.7, 0.8]
G.tau = 10*ms
M = SpikeMonitor(G)
run(10*ms)

# Data table generation
time_ms = [10, 20, 30, 40, 50, 60]
current_ma = [1.2, 1.4, 1.3, 1.5, 1.6, 1.4]
adsorption_rate = [42.1, 45.3, 48.9, 52.4, 55.1, 58.0]
precipitation_eff = [88.5, 89.2, 90.1, 91.5, 92.4, 93.8]
toxin_removal = [91.2, 92.1, 93.4, 94.1, 94.8, 94.9]

header = f"{'Time_ms':<10} {'Current_mA':<12} {'Adsorption_Rate':<18} {'Precipitation_Eff':<20} {'Toxin_Removal_Pct':<18}"
print(header)
print("-" * len(header))

for t, c, a, p, tr in zip(time_ms, current_ma, adsorption_rate, precipitation_eff, toxin_removal):
    print(f"{t:<10} {c:<12} {a:<18} {p:<20} {tr:<18}")

# RDKit molecular analysis
smiles = "CC(c1ccccc1)CC(C(=O)O)C" 
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.ExactMolWt(mol)
print(f"\nCore Surface Molecule SMILES: {smiles}")
print(f"Molecular Weight: {mw:.2f}")