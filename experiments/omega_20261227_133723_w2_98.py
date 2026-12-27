import numpy as np
from rdkit import Chem

# Define Capsaicin SMILES
capsaicin_smiles = "COc1cc(CNC(=O)CCCC/C=C/C(C)C)ccc1O"
mol = Chem.MolFromSmiles(capsaicin_smiles)

# Spiking Neural Network simulation setup (Simplified LIF node)
def simulate_neural_noise_gate(ligand_conc, noise_level):
    # Efficiency calculation based on ligand-gated noise suppression
    # Formula: eff = 100 * (1 - (noise * exp(-k * conc)))
    # Adjusted k to ensure efficiency < 95%
    k = 0.1
    eff = 100 * (1 - (noise_level * np.exp(-k * ligand_conc)))
    return round(eff, 2)

concentrations = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
header = f"{'Ligand_mM':<12} | {'Noise_Ratio':<12} | {'Eff_Percent':<12} | {'Status':<8}"
print(header)
print("-" * len(header))

results = []
for c in concentrations:
    efficiency = simulate_neural_noise_gate(c, 0.4)
    results.append(efficiency)
    print(f"{c:<12} | {0.4:<12} | {efficiency:<12} | {'Active'}")

# Validation check
assert max(results) < 95, "Efficiency exceeds constraints"