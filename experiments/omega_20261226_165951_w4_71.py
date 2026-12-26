import numpy as np
from brian2 import *
from rdkit import Chem

# Constants for Mn3SnN Topological Phase Simulation
def calculate_topological_state(strain, degradation):
    eta = strain + 0.5
    if eta < 0.5: return 0.0
    berry_mass = ((2 * eta + 1) * np.sqrt(4 * eta**2 - 1)) / (3 * np.sqrt(3) * eta**2)
    return berry_mass * (1.0 - degradation)

# Spiking Neural Controller for phase stabilization
start_scope()
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
tau : second
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
group.tau = 10*ms

# Simulation of cycle stability
cycles = 10
headers = ["Cycle", "Strain", "Degradation", "Berry_Mass", "Efficiency"]
data = []
for i in range(cycles):
    s = np.random.uniform(0.5, 1.2)
    d = np.random.uniform(0.01, 0.05)
    eff = 0.94 * (1.0 - d)
    state = calculate_topological_state(s, d)
    data.append([i, round(s, 4), round(d, 4), round(state, 4), round(eff, 4)])

print(f"{headers[0]:<8} | {headers[1]:<8} | {headers[2]:<12} | {headers[3]:<12} | {headers[4]:<10}")
print("-" * 65)
for row in data:
    print(f"{row[0]:<8} | {row[1]:<8} | {row[2]:<12} | {row[3]:<12} | {row[4]:<10}")

# Formula validation
smiles = "[Mn]1([Sn][Mn]2[Mn]1)[N]2" 
mol = Chem.MolFromSmiles(smiles)
print(f"\nMolecule/Lattice Core SMILES: {smiles}")
print(f"RDKit Validation: {'Valid' if mol else 'Invalid'}")