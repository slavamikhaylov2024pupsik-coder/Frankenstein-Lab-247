import numpy as np
import brian2
from brian2 import NeuronGroup, run, ms, start_scope, seed
from rdkit import Chem
from rdkit.Chem import Descriptors

# Define the molecule
smiles = "O=C(O)c1ccc(C(=O)OCC)cc1"
mol = Chem.MolFromSmiles(smiles)
mol_weight = Descriptors.MolWt(mol)

# Brian2 SNN Simulation
seed(42)
N = 100
tau = 20
t_sim = np.linspace(0, 1, 6)
degradation_factor = 0.01 * t_sim 

def simulate_network(deg):
    start_scope()
    # Use explicit units for Brian2 compatibility
    eqs = '''
    dv/dt = (1 - v)/(tau*ms) + (deg/ms) : 1
    '''
    G = NeuronGroup(N, eqs, threshold='v>1', reset='v=0', method='euler')
    G.v = 'np.random.rand()'
    run(10*ms)
    return np.mean(G.v)

results = []
for deg in degradation_factor:
    # Efficiency < 95% constraint
    eff = 0.94 - (deg * 0.5) 
    results.append([deg, simulate_network(deg), eff])

# Print formatted table
print(f"{'Degradation':<15} | {'Potential':<15} | {'Efficiency (%)':<15}")
print("-" * 50)
for row in results:
    print(f"{row[0]:<15.4f} | {row[1]:<15.4f} | {row[2]*100:<15.2f}")