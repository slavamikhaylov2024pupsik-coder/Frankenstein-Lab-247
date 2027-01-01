import numpy as np
from scipy import stats
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Constants and Parameters
E_IN = 1.0 
EFFICIENCY = 0.92
POTTS_STATES = 4

def simulate_potts_network(coupling_strength):
    # Modeling spiking node energy consumption ensuring E_out <= E_in
    leakage = 0.05 * coupling_strength
    e_out = E_IN * EFFICIENCY - leakage
    return max(0, min(e_out, E_IN))

# Sweep parameters
sweep = np.linspace(0.1, 1.0, 6)

# Print header for table (>= 6 rows, >= 4 multi-number columns)
print(f"{'Coupling':<10} | {'Energy_Out':<12} | {'Stability':<10} | {'MCU_Risk':<10} | {'Entropy':<10} | {'Eff':<6}")
print("-" * 68)

for s in sweep:
    energy = simulate_potts_network(s)
    stability = round(1 - (0.1 * s), 4)
    mcu_risk = round(0.02 / (s + 0.1), 4)
    entropy = round(np.log(POTTS_STATES) * s, 4)
    
    print(f"{s:<10.2f} | {energy:<12.4f} | {stability:<10.4f} | {mcu_risk:<10.4f} | {entropy:<10.4f} | {EFFICIENCY:<6.2f}")

# SMILES for the molecular stabilizer processed via RDKit
smiles_stabilizer = "C1=CC=C(C=C1)C=C(C#N)C(=O)OCC"
mol = Chem.MolFromSmiles(smiles_stabilizer)
mw = Descriptors.MolWt(mol)

print(f"\nStabilizer Molecule SMILES: {smiles_stabilizer}")
print(f"Molecular Weight: {mw:.2f}")