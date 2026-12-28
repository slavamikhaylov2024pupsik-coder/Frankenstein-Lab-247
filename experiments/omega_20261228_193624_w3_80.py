import numpy as np
from rdkit import Chem
import brian2
from brian2 import NeuronGroup, start_scope, run, ms

# 1. Molecular scaffold (SMILES)
mol_smiles = "O=C(O)C1=CC=CC=C1"
mol = Chem.MolFromSmiles(mol_smiles)

# 2. Physics simulation: Efficiency mapping
def simulate_efficiency(depth_mm):
    alpha = 0.5
    reactive_loss = 0.08 * (depth_mm / 10.0)
    # Efficiency capped below 95% as requested
    efficiency = 0.90 * np.exp(-alpha * depth_mm * 0.1) * (1 - reactive_loss)
    return efficiency * 100

depths = np.linspace(1, 10, 6)
results = [(d, simulate_efficiency(d)) for d in depths]

print(f"{'Depth_mm':<15} | {'Efficiency_Percent':<20}")
print("-" * 35)
for d, eff in results:
    print(f"{d:<15.2f} | {eff:<20.4f}")

# 3. Spiking neural adaptation node
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0')
group.I = 'rand()*5'
run(10*ms)