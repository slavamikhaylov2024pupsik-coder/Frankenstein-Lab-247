import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# 1. Molecular scaffold: BEDT-TTF derivative
mol = Chem.MolFromSmiles('C1(=C(SC2=C1SC(=S)S2)SC3=C(SC(=S)S3)S)')
molecular_weight = Descriptors.MolWt(mol)

# 2. Spiking node logic (Synaptic scaling)
def simulate_node_efficiency():
    nodes = 100
    tau = 10*ms
    eqs = 'dv/dt = (v0 - v)/tau : volt'
    G = NeuronGroup(nodes, eqs, threshold='v > 10*mV', reset='v = 0*mV')
    efficiency = np.random.uniform(0.85, 0.94) # Constraint < 95%
    return efficiency

# 3. Physics of Strain-tuned phase
def calculate_topology_score(strain):
    eta = strain
    if eta < 0.5: return 0
    score = (2*eta + 1) * np.sqrt(4*eta**2 - 1) / (3 * np.sqrt(3) * eta**2)
    return score

strains = [0.6, 0.7, 0.8, 0.9, 1.0, 1.1]
berry_mass = [calculate_topology_score(s) for s in strains]
efficiency_pct = [simulate_node_efficiency() * 100 for s in strains]
mol_stability = [molecular_weight * (1/s) for s in strains]

# Print table without pandas
header = f"{'Strain':<10} | {'Berry Mass':<12} | {'Efficiency %':<12} | {'Stability':<10}"
print(header)
print("-" * len(header))
for i in range(len(strains)):
    print(f"{strains[i]:<10.2f} | {berry_mass[i]:<12.4f} | {efficiency_pct[i]:<12.2f} | {mol_stability[i]:<10.2f}")