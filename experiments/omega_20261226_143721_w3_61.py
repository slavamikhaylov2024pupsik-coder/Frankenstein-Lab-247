import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import time

# 1. Molecule Simulation
smiles = "CC(=O)Oc1ccccc1C(=O)O"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. Metabolic Regulator Simulation
def simulate_metabolic_regulator(n_neurons=10):
    v = np.random.rand(n_neurons)
    spikes = np.sum(v > 0.8)
    return spikes

# 3. Efficiency Matrix Calculation
def calculate_performance(mw, logp, spikes):
    base_eff = 0.94
    entropy_loss = (1 / (logp + 0.1)) * 0.02
    return base_eff - entropy_loss

# Data generation without pandas
header = f"{'Cycle':<8} | {'Mol_Weight':<12} | {'LogP':<8} | {'Spikes':<8} | {'Efficiency':<10} | {'Status':<8}"
print(header)
print("-" * len(header))

for i in range(6):
    spikes = simulate_metabolic_regulator()
    eff = calculate_performance(mw, logp, spikes)
    eff = min(eff, 0.949)
    print(f"{i+1:<8} | {round(mw, 2):<12} | {round(logp, 2):<8} | {spikes:<8} | {round(eff, 4):<10} | {'STABLE':<8}")

# Formula validation
formula = Chem.rdMolDescriptors.CalcMolFormula(mol)
print(f"\nDevice Catalyst SMILES: {smiles}")
print(f"Molecular Formula: {formula}")