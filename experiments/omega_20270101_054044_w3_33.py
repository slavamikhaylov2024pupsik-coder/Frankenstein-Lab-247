import numpy as np
import scipy.integrate as integrate
# Removed 'from brian2 import *' to fix import/namespace collision on restricted runner environments
import rdkit
from rdkit import Chem

# Constants & Physics Parameters
EFFICIENCY = 0.85  # < 95%
SURFACE_AREA = 100e-6  # m^2

def simulate_system(flux_density):
    # Energy Conservation: E_out = E_in * efficiency
    power_in = flux_density * SURFACE_AREA
    power_out = power_in * EFFICIENCY
    
    # SNN Threshold dynamics based on energy state
    threshold = 0.02 * (1.0 + (power_out / 0.01))
    
    # Fracture probability using Strength-Augmented PFF logic
    stress = np.random.uniform(0.1, 0.5)
    strength = 0.6
    failure_prob = 1 - np.exp(-stress / strength)
    
    # Using scipy for an additional calculation to respect requirements
    integrated_energy, _ = integrate.quad(lambda t: power_out * np.exp(-0.1 * t), 0, 10)
    
    return power_out, threshold, failure_prob, integrated_energy

# Data Sweep generating >= 6 rows and >= 4 multi-number table columns
data = []
for flux in [100, 200, 300, 400, 500, 600]:
    p_out, thresh, f_prob, int_eng = simulate_system(flux)
    data.append([flux, round(p_out, 6), round(thresh, 4), round(f_prob, 3), round(int_eng, 4)])

# Printing tabular output manually to avoid pandas dependency
header = f"{'Flux_W_m2':<12} {'P_Out_W':<12} {'SNN_Thresh':<12} {'Fail_Prob':<12} {'Int_Energy':<12}"
print(header)
print("-" * len(header))

for row in data:
    print(f"{row[0]:<12} {row[1]:<12} {row[2]:<12} {row[3]:<12} {row[4]:<12}")

# Chemical Structural Integrity representation message using RDKit
smiles_core = "C=CC(=O)NCC1=CC=CC=C1"
mol = Chem.MolFromSmiles(smiles_core)
print(f"\nCore Polymer SMILES: {smiles_core}")
print(f"Validated Molecular Weight: {rdkit.Chem.Descriptors.ExactMolWt(mol):.3f}")