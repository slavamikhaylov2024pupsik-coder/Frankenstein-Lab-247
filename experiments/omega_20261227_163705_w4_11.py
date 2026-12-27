import numpy as np
from brian2 import *
from rdkit import Chem

def simulate_tpsi_efficiency(n_samples=10):
    # Efficiency < 95% constraint: adjust parameters
    R = np.linspace(50e-6, 500e-6, n_samples)
    scattering_loss = 0.15 * np.exp(-1e-4 / R)
    efficiency = 0.92 * (1 - scattering_loss)
    return R * 1e6, efficiency

radii, effs = simulate_tpsi_efficiency()

header = f"{'Radius (um)':<15} | {'Efficiency':<15} | {'State':<10}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{radii[i]:<15.2f} | {effs[i]:<15.4f} | {'Stable':<10}")

# Use Brian2 scope management
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='exact')
group.I = '0.5 + 0.1 * rand()'
run(10*ms)

mol = Chem.MolFromSmiles('O=C1CC(C)CC1')
print(f"\nMolecular Scaffold SMILES: {Chem.MolToSmiles(mol)}")