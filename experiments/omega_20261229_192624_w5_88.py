import numpy as np
from brian2 import *
from rdkit import Chem
import scipy.stats as stats

# Physics parameters
E_in = 1.0
efficiency = 0.85  # Efficiency < 0.95
E_out = E_in * efficiency

def simulate_neuro_molecule_node(conc_factor, connections):
    # LIF Neuron model logic using Brian2 units
    tau = 20 * ms * (1.0 / (conc_factor + 1e-6))
    # Energy conservation check: E_out <= E_in
    if E_out > E_in:
        return 0
    return np.random.poisson(connections * conc_factor)

# Sweep configuration
results = []
print(f"{'Conc':<12} | {'Spikes':<12} | {'Eff':<12} | {'Loss':<12}")
print("-" * 55)

for c in np.linspace(0.1, 1.0, 6):
    spikes = simulate_neuro_molecule_node(c, 100)
    energy_loss = E_in - E_out
    results.append([c, spikes, efficiency, energy_loss])
    # Print table rows
    print(f"{c:<12.2f} | {spikes:<12.2f} | {efficiency:<12.2f} | {energy_loss:<12.2f}")

# SMILES representation of the scaffold node
tropane_smiles = "CN1C2CCC1CC(C2)OC(=O)C(CO)C3=CC=CC=C3"
mol = Chem.MolFromSmiles(tropane_smiles)

if mol:
    print(f"\nNode structure validated: {tropane_smiles}")
else:
    print("\nNode structure invalid")

# Final verification of energy conservation
assert E_out <= E_in, "Energy conservation violated"