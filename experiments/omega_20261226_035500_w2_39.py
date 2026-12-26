import numpy as np
from rdkit import Chem
from brian2 import *

# 1. Molecular scaffold (SMILES)
mol = Chem.MolFromSmiles("C1=CC=C(C=C1)P(C2=CC=CC=C2)C3=CC=CC=C3")
smiles_rep = Chem.MolToSmiles(mol)

# 2. Spiking neuron control logic
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(3, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = [0.8, 0.9, 0.7]

# 3. Physics simulation: Gamow factor adaptation
def gamow_efficiency(energy, barrier_height):
    return 0.94 * np.exp(-np.sqrt(barrier_height / energy))

energies = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
stoich = [gamow_efficiency(e, 2.0) for e in energies]
entropy = [0.05 + (e * 0.1) for e in energies]
fire = [0.85, 0.88, 0.91, 0.89, 0.87, 0.86]
stability = [0.92, 0.91, 0.90, 0.93, 0.92, 0.91]
purity = [0.89, 0.90, 0.91, 0.92, 0.93, 0.94]

# Print table using standard formatting (replacing pandas)
header = f"{'Energy':<10} | {'Stoich':<10} | {'Entropy':<10} | {'Fire':<10} | {'Stability':<10} | {'Purity':<10}"
print(header)
print("-" * len(header))
for i in range(len(energies)):
    print(f"{energies[i]:<10.1f} | {stoich[i]:<10.4f} | {entropy[i]:<10.2f} | {fire[i]:<10.2f} | {stability[i]:<10.2f} | {purity[i]:<10.2f}")

print(f"\nCore Mechanism: {smiles_rep}")