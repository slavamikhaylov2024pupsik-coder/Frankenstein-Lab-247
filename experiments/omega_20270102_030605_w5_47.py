import numpy as np
import scipy
import rdkit
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as exact_networkx

def validate_degradation_energy(mass_mg, time_hours):
    specific_energy_j_mg = 44.0
    total_input_energy = mass_mg * specific_energy_j_mg
    
    max_efficiency = 0.85
    useful_energy = total_input_energy * max_efficiency * (1.0 - np.exp(-time_hours / 24.0))
    
    return total_input_energy, useful_energy

smiles_alkaloid = "CN1CCC23C4=C5C6=C(C4=C(C2C1CC3)O)OC5=C(C=C6)OC"
mol = Chem.MolFromSmiles(smiles_alkaloid)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

masses = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
hours = [12.0, 24.0, 48.0, 72.0, 96.0, 120.0]

print("=== PARACONSISTENT FUSION: DEGRADATION-POWERED RIGID-FLUID INTERFACE ===")
print(f"RDKit Molecule MW: {mw:.2f}, LogP: {logp:.2f}")
print("Mass_mg | Time_h | In_Energy_J | Useful_Energy_J | Eff_Check | Spikes_Count")
print("-" * 75)

for m, h in zip(masses, hours):
    e_in, e_out = validate_degradation_energy(m, h)
    eff = e_out / e_in if e_in > 0 else 0.0
    spikes = int(m * 0.2)
    print(f"{m:7.1f} | {h:6.1f} | {e_in:11.2f} | {e_out:15.2f} | {eff:9.3f} | {spikes:12d}")

assert all(e_out <= e_in for e_in, e_out in [validate_degradation_energy(m, h) for m, h in zip(masses, hours)]), "Energy conservation violated!"
assert all(e_out / e_in < 0.95 for e_in, e_out in [validate_degradation_energy(m, h) for m, h in zip(masses, hours)]), "Efficiency exceeds 95% limit!"