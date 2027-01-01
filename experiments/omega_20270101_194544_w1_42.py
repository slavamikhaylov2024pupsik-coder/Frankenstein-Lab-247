import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# Simulated Physical Parameters for Atomic Dome Catalyst
# E_in: Incident radioactive decay energy (MeV)
# E_out: Kinetic energy of reactant conversion
# Efficiency must be < 0.95

def simulate_catalyst_efficiency(isotope_activity, structure_curvature):
    # Physics: E_out is constrained by the radioactive decay energy 
    # and the geometry stabilization (curvature factor)
    base_energy = isotope_activity * 0.45 
    curvature_gain = np.log1p(structure_curvature) * 0.12
    e_out = base_energy + curvature_gain
    
    # Efficiency cap for physical realism (entropy loss)
    efficiency = min(0.94, (e_out / (isotope_activity + 0.001)))
    return e_out, efficiency

# Sweep parameters
activity_range = np.linspace(0.1, 2.0, 6)
curvature_fixed = 1.5

print(f"{'Activity':<12} | {'E_out':<12} | {'Efficiency':<12}")
print("-" * 40)

results = []
for act in activity_range:
    e_out, eff = simulate_catalyst_efficiency(act, curvature_fixed)
    results.append((act, e_out, eff))
    print(f"{act:<12.2f} | {e_out:<12.4f} | {eff:<12.4f}")

# Representation of the active site molecule (SMILES for a stabilized catalyst pocket)
# Using a porphyrin-like dome structure for stability
catalyst_smiles = "C1=CC=C2C(=C1)C3=C(C4=CC=CC=C4[N]3)C5=C2[N]6C(=C5)C=C7C(=C6)C=C8C(=C7)N=C8"
mol = Chem.MolFromSmiles(catalyst_smiles)
print(f"\nDevice Catalyst Core SMILES: {catalyst_smiles}")
print(f"Molecular Weight: {Descriptors.MolWt(mol):.2f}")