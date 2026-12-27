import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_aged_polymer = "CC(C1=CC=CC=C1)CC(C1=CC=C(O)C=C1)CC(C1=CC=C(C=O)C=C1)"
mol = Chem.MolFromSmiles(smiles_aged_polymer)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

def simulate_spiking_interface(surface_roughness, toxin_concentration):
    base_freq = 10.0
    reactivity = surface_roughness * 0.15
    spike_freq = base_freq + (toxin_concentration * reactivity)
    efficiency = min(94.8, (spike_freq / 200.0) * 100)
    return spike_freq, efficiency

scenarios = [
    {"name": "Initial Polymer", "roughness": 1.0, "toxin": 0.1},
    {"name": "UV-Aged 24h", "roughness": 2.5, "toxin": 0.5},
    {"name": "Bio-Colonized", "roughness": 4.8, "toxin": 1.2},
    {"name": "Max Oxidized", "roughness": 8.2, "toxin": 2.5},
    {"name": "Interface Saturation", "roughness": 12.0, "toxin": 5.0},
    {"name": "Entropy Limit", "roughness": 15.5, "toxin": 10.0}
]

results = []
for s in scenarios:
    freq, eff = simulate_spiking_interface(s["roughness"], s["toxin"])
    results.append([s["name"], s["roughness"], s["toxin"], f"{freq:.2f} Hz", f"{eff:.2f}%"])

print("--- Molecular Analysis (RDKit) ---")
print(f"SMILES: {smiles_aged_polymer}")
print(f"Molecular Weight: {mw:.2f} g/mol")
print(f"LogP (Hydrophobicity): {logp:.2f}")

print("\n--- Spiking Interface Performance ---")
header = f"{'Phase':<22} | {'Roughness':<10} | {'Toxin (uM)':<10} | {'Frequency':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row[0]:<22} | {row[1]:<10.1f} | {row[2]:<10.1f} | {row[3]:<10} | {row[4]:<10}")

kB = 1.38e-23
T = 298.15
print(f"\nThermal Noise Floor at {T}K: {kB * T:.2e} J")