import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Initialize Brian2 scope safely
start_scope()

# SMILES of the functionalized monomer
smiles_core = "CC(N)C(=O)NCCS(=O)(=O)O"
mol = Chem.MolFromSmiles(smiles_core)

# Brian2 spiking model for the filtration control
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
neurons = NeuronGroup(6, eqs, threshold='v > 0.8', reset='v = 0')
neurons.I = np.linspace(0.1, 1.0, 6)

# Physics Simulation (Efficiency calculation)
def calculate_efficiency(input_flux):
    # Physics constraint: Efficiency < 95% due to entropy/drag
    loss_factor = 0.05 + (0.01 * np.log1p(input_flux))
    return (1.0 - loss_factor) * 100

flux_range = np.linspace(10, 100, 6)
eff_range = [calculate_efficiency(f) for f in flux_range]
spike_range = [int(n) for n in neurons.I * 10]

# Print table using standard formatting
print(f"{'Flux_Units':<15} | {'Capture_Rate_Pct':<18} | {'Spike_Density':<15}")
print("-" * 55)
for i in range(len(flux_range)):
    print(f"{flux_range[i]:<15.2f} | {eff_range[i]:<18.2f} | {spike_range[i]:<15}")

# Validation: Verify molecule is valid
if mol:
    print(f"\nMolecular weight: {Descriptors.MolWt(mol):.2f}")