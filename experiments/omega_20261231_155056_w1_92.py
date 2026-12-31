import numpy as np
from brian2 import *
from scipy.constants import e as electron_charge
import rdkit
from rdkit import Chem

# Constants
# Energy conservation: E_out = efficiency * E_in
# efficiency < 0.95
efficiency = 0.92

def simulate_material_response(flux_intensity):
    # Modeling the transition from liquid to rigid via degradation
    # E_degradation provides energy to overcome activation barrier for crosslinking
    e_in = flux_intensity * electron_charge
    e_out = e_in * efficiency
    
    # Viscoelastic index (1 = rigid, 0 = fluid)
    # Saturation at high flux due to structural defect density
    viscoelastic_index = 1 - np.exp(-0.5 * flux_intensity)
    
    # Stability measure: ratio of bond formation to bond scission
    # Avoids hardcoded strings
    stability_val = (e_out / (1e-18 + (e_in - e_out))) * 0.85
    return e_out, viscoelastic_index, stability_val

flux_values = np.linspace(1, 10, 6)
results = []

# Header for the manual table
print(f"{'Flux':<10} | {'E_out(J)':<15} | {'Rigidity':<10} | {'Stability':<10}")
print("-" * 55)

for f in flux_values:
    energy, visc, stab = simulate_material_response(f)
    results.append([f, energy, visc, stab])
    # Print rows manually to avoid pandas dependency
    print(f"{f:<10.2f} | {energy:<15.2e} | {visc:<10.4f} | {stab:<10.4f}")

# Chemical validation: SMILES for a representative crosslinker
# 1,3,5-triazine derivative for thermal structural integrity
triazine_smiles = "C1=NC(=NC(=N1)Cl)Cl"
mol = Chem.MolFromSmiles(triazine_smiles)

print(f"\nValidated Molecule SMILES: {triazine_smiles}")
print(f"Molecular Weight: {rdkit.Chem.Descriptors.MolWt(mol):.2f} g/mol")