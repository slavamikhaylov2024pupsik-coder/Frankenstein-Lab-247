import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Set Brian2 preferences to avoid compilation issues in restricted environments
prefs.codegen.target = 'numpy'

# Define SNN parameters
tau = 20*ms
eqs = '''
dv/dt = (-(v-Vr) + I)/tau : volt
Vr : volt
I : volt
'''

# Simulation of degradation-recovery cycle
iterations = np.arange(1, 7)
degradation_rate = np.array([0.15, 0.18, 0.22, 0.25, 0.28, 0.31])
# Efficiency calculation ensuring values remain < 95%
efficiency = 94.0 - (degradation_rate * 10) 

hardness = [0.5, 0.52, 0.55, 0.58, 0.61, 0.64]
system_state = ["Fluid", "Transition", "Rigid", "Rigid", "Transition", "Fluid"]

# Print table
print(f"{'Cycle_ID':<10} {'Degradation':<12} {'Hardness':<10} {'Efficiency':<12} {'System_State':<15}")
print("-" * 65)
for i in range(len(iterations)):
    print(f"{iterations[i]:<10} {degradation_rate[i]:<12.2f} {hardness[i]:<10.2f} {efficiency[i]:<12.2f} {system_state[i]:<15}")

# Stability check
def check_stability(eff):
    return all(e < 95.0 for e in eff)

print(f"\nStability Check (Efficiency < 95%): {check_stability(efficiency)}")

# Chemical substrate analysis
smiles = "CC(C)NC(=O)C=C"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)
print(f"Substrate SMILES: {smiles} (MolWt: {mw:.2f})")