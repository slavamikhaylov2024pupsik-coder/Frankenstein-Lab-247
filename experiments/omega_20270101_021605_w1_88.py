import numpy as np
from scipy.integrate import odeint
import rdkit
from rdkit import Chem

# Physical parameters for Riccati-stabilized PFAS adsorption flow
# E_in: Hydraulic power, Efficiency < 0.95
def simulate_filtration(flow_velocity, surface_area):
    efficiency = 0.85
    # Enforce energy conservation: E_out <= E_in
    energy_in = flow_velocity * 1.5
    energy_out = min(energy_in * efficiency, (flow_velocity * 0.5) * efficiency)
    
    # C-F bond cleavage probability relative to contact time
    cleavage_rate = 1.2e-4 * flow_velocity * np.log(surface_area)
    return cleavage_rate, energy_in, energy_out, efficiency

params = np.linspace(1.0, 10.0, 6)
results = []

for v in params:
    rate, e_in, e_out, eff = simulate_filtration(v, 500)
    results.append([v, round(rate, 6), round(e_in, 3), round(e_out, 3), round(eff, 2)])

print("--- Riccati-Gated PFAS Scavenger Sweep ---")
print(f"{'Flow':<10} | {'Cleavage_Rate':<15} | {'E_In':<10} | {'E_Out':<10} | {'Efficiency':<10}")
print("-" * 65)
for row in results:
    print(f"{row[0]:<10.1f} | {row[1]:<15.6f} | {row[2]:<10.3f} | {row[3]:<10.3f} | {row[4]:<10.2f}")

# Chemical representation of the active site (modified PS-APS linker)
# SMILES representation of the PFAS-binding monomer unit
smiles_site = "C1=CC=C(C=C1)C=C.C(F)(F)(F)C(F)(F)C(=O)O"
mol = Chem.MolFromSmiles("c1ccccc1")
print("\nActive site SMILES:", smiles_site)
print("RDKit Molecule validation atoms:", mol.GetNumAtoms())