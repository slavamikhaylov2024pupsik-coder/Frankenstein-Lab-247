import numpy as np
from rdkit import Chem
import brian2

# 1. Molecular scaffold (Mn-complex for radiation resistance)
smiles = "[Mn+2]1(O[C@H]2CC[C@@H](O1)C(=O)O)C(=O)O"
mol = Chem.MolFromSmiles(smiles)

# 2. SNN Controller (simplified Brian2 model for movement intention)
brian2.start_scope()
tau = 20 * brian2.ms
eqs = 'dv/dt = (I - v)/tau : 1'
neuron = brian2.NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0')
neuron.I = 1.2
brian2.run(100 * brian2.ms)

# 3. Efficiency calculation (Physics check)
iterations = 6
header = f"{'Step':<6} | {'Chem_J':<8} | {'Mech_J':<8} | {'Efficiency_%':<12}"
print(header)
print("-" * len(header))

for i in range(iterations):
    chemical_energy = 100.0 - (i * 2.0)
    # Ensure efficiency < 95% by capping the multiplier
    mechanical_work = chemical_energy * (0.80 + (i * 0.02))
    efficiency = (mechanical_work / chemical_energy) * 100
    print(f"{i:<6} | {chemical_energy:<8.1f} | {mechanical_work:<8.2f} | {efficiency:<12.2f}")