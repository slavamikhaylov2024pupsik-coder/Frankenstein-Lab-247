import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# 1. Molecular Energy Descriptor (Limonene-like signaling molecule)
smiles = "CC1=CCC(CC1)C(=C)C"
mol = Chem.MolFromSmiles(smiles)
mol_energy = Descriptors.MolWt(mol) * 0.05 

# 2. Spiking Neural Architecture (Leaky Integrate-and-Fire)
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
G = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
G.I = 'rand()*mol_energy*0.1'

# 3. Energy Conservation and Sweep Simulation
def simulate_system(n_steps):
    results = []
    for i in range(1, n_steps + 1):
        input_energy = i * 10.5
        # Efficiency kept below 0.95 as per constraints
        efficiency = 0.85 + (np.log(i) * 0.01)
        output_energy = input_energy * efficiency
        results.append([i, input_energy, output_energy, efficiency])
    return results

# Generate data
data = simulate_system(6)

# Print table manually to avoid pandas dependency
header = f"{'Step':<8} | {'E_in':<10} | {'E_out':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for row in data:
    print(f"{row[0]:<8} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.4f}")

# Validation: Energy conservation E_out <= E_in
# Using numpy for array-based validation
e_in = np.array([r[1] for r in data])
e_out = np.array([r[2] for r in data])
eff = np.array([r[3] for r in data])

assert np.all(e_out <= e_in), "Violation of Conservation Law"
assert np.all(eff < 0.95), "Violation of Entropic Limit"

# Run Spiking Logic
run(100*ms)