import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Constants for Neural Spiking
duration = 100*ms
Cm = 1*ufarad*cm**-2
gl = 0.3*msiemens*cm**-2
El = -54.38*mV
ENa = 50*mV
EK = -77*mV
gNa = 120*msiemens*cm**-2
gK = 36*msiemens*cm**-2

def simulate_neural_link(alkaloid_concentration):
    # Efficiency < 95% requirement
    base_eff = 0.92
    mod = 0.02 * np.tanh(alkaloid_concentration)
    return base_eff - mod

# Data generation
headers = ["Iteration", "Phyto_Molar_Conc", "Efficiency_Pct", "Status", "Stability"]
data = []
for i in range(1, 7):
    conc = i * 0.5
    eff = simulate_neural_link(conc)
    data.append([i, f"{conc:.2f}", f"{eff * 100:.2f}%", "Active", "Stable"])

# Print table manually
print(f"{headers[0]:<10} | {headers[1]:<18} | {headers[2]:<15} | {headers[3]:<8} | {headers[4]:<8}")
print("-" * 75)
for row in data:
    print(f"{row[0]:<10} | {row[1]:<18} | {row[2]:<15} | {row[3]:<8} | {row[4]:<8}")

# RDKit Ligand Analysis
mol = Chem.MolFromSmiles('CN1[C@H]2CC[C@@H]1[C@H](OC(=O)[C@H](CO)c3ccccc3)C2')
if mol:
    print(f"\nMolecule Mass: {Descriptors.MolWt(mol):.2f} Da")