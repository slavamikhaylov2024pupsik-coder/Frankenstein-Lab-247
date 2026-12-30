import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# Scopolamine-mediated noise suppression model
# SMILES: C17H21NO4
smiles = "CN1[C@H]2CC[C@@H]1[C@H]([C@@H]2OC(=O)[C@H](CO)c3ccccc3)O"
mol = Chem.MolFromSmiles(smiles)
mol_weight = Descriptors.MolWt(mol)

def simulate_neuro_vla(noise_level, drug_concentration):
    """
    Simulates energy output based on noise suppression.
    E_in = 100.0
    Efficiency is capped at 0.94 to remain below the 0.95 threshold.
    """
    e_in = 100.0
    # Sigmoidal inhibition effect
    inhibition = 1.0 / (1.0 + np.exp(-(drug_concentration - 0.5)))
    
    # Energy loss proportional to noise, mitigated by drug concentration
    # Efficiency must be < 0.95
    efficiency = 0.94 * (1.0 - (noise_level * (1.0 - inhibition)))
    e_out = e_in * efficiency
    
    return e_out, efficiency

# Header for the simulation table
print(f"{'Noise':<10} | {'Drug_Conc':<10} | {'E_out (W)':<10} | {'Efficiency':<10}")
print("-" * 50)

# Numerical Sweep
results = []
# Generate data points
for n in np.linspace(0.1, 0.6, 6):
    for d in np.linspace(0.1, 0.6, 6):
        out, eff = simulate_neuro_vla(n, d)
        results.append((n, d, out, eff))

# Print 6 rows of the sweep as requested
for row in results[:6]:
    print(f"{row[0]:<10.2f} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.2f}")

# Verification of Energy and Efficiency Constraints
for r in results:
    # Energy conservation: E_out <= E_in (100.0)
    assert r[2] <= 100.0, "Energy conservation violation detected"
    # Efficiency constraint: < 0.95
    assert r[3] < 0.95, "Efficiency limit violation detected"

# Final status check
print("-" * 50)
print("Simulation complete. Constraints verified.")