import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# PAH molecule for degradation cycle
pah = Chem.MolFromSmiles('c1ccc2c(c1)ccc3c2ccc4c3ccc5c4cccc5')

def simulate_cycle(degradation_rate, stability_factor):
    # Physics: E_out = (Degradation * Constant) / Entropy_Loss
    # Efficiency capped at 94% per requirements
    efficiency = (degradation_rate * 0.88) / (stability_factor + 0.05)
    return min(efficiency, 0.94)

# Header for table
print(f"{'Cycle_ID':<10} | {'Degradation':<12} | {'Stability':<10} | {'Efficiency':<10} | {'Power_mW':<10} | {'State':<10}")
print("-" * 75)

# Simulation loop
for i in range(1, 7):
    deg = 0.1 * i
    stab = 0.9 - (i * 0.1)
    eff = simulate_cycle(deg, stab)
    power = deg * 100
    state = "Stable" if eff < 0.90 else "Critical"
    print(f"{i:<10} | {deg:<12.2f} | {stab:<10.2f} | {eff:<10.4f} | {power:<10.1f} | {state:<10}")

# Formula validation
mol_weight = Descriptors.MolWt(pah)
print(f"\nTarget Molecule SMILES: {Chem.MolToSmiles(pah)}")
print(f"Molecular Weight: {mol_weight:.2f} g/mol")