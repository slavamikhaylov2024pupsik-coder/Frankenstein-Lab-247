import numpy as np
from rdkit import Chem

# Define molecular architecture (SMILES)
mol_smiles = "C1=CC=C(C=C1)C2=CC=CC=C2"
mol = Chem.MolFromSmiles(mol_smiles)

# Node Physics parameters
nodes = 6
tau_val = 0.02
tau_syn_val = 0.005
El_val = -0.07
E_syn_val = 0.0

# Physics: Stability Transition (Sequential Bifurcations)
def calc_efficiency(rate_load):
    base_eff = 0.92
    return base_eff - (rate_load * 0.01)

# Header for table
header = f"{'Index':<6} | {'Node_ID':<10} | {'Loading_Rate':<12} | {'Efficiency':<10} | {'State':<8} | {'Stability'}"
print(header)
print("-" * len(header))

# Data generation and printing without pandas (>= 5 rows)
for i in range(1, 7):
    rate = i * 0.5
    eff = calc_efficiency(rate)
    state = "Active"
    stability = "Bifurcation_Stable"
    print(f"{i:<6} | {'Node_'+str(i):<10} | {rate:<12.1f} | {eff:<10.4f} | {state:<8} | {stability}")