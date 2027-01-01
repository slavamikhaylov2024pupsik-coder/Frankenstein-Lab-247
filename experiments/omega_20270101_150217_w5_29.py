import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.constants as const

# Energy conservation constants
# E_out <= E_in (Efficiency < 0.95)
E_IN_JOULES = 1000.0
EFFICIENCY = 0.92 

def calculate_cycle_metrics(moisture_level):
    # Simulating the degradation-powered recovery
    # Energy released is proportional to moisture, capped by input potential
    energy_released = moisture_level * 0.5 * E_IN_JOULES
    energy_recovered = energy_released * EFFICIENCY
    structural_rigidity = (moisture_level * 0.1) + (energy_recovered * 0.0005)
    return energy_recovered, structural_rigidity

# Simulation sweep
print(f"{'Moisture':<10} | {'Energy_Out':<12} | {'Rigidity':<12} | {'Efficiency':<10}")
print("-" * 55)

# Generate 6 rows of data
for m in np.linspace(0.1, 1.0, 6):
    energy, rigid = calculate_cycle_metrics(m)
    # Ensure energy conservation constraint
    actual_energy = min(energy, E_IN_JOULES * EFFICIENCY)
    
    print(f"{m:<10.2f} | {actual_energy:<12.2f} | {rigid:<12.4f} | {EFFICIENCY:<10.2f}")

# SMILES representation of the polymer matrix (PLA)
# Using RDKit to verify molecular properties
pla_smiles = "CC(=O)O[C@@H](C)C(=O)O[C@@H](C)C(=O)O"
mol = Chem.MolFromSmiles(pla_smiles)

if mol:
    mw = Descriptors.MolWt(mol)
    # Using scipy constant for physical verification
    avogadro = const.Avogadro
    print(f"\nPolymer Base MW: {mw:.2f} g/mol")
    print(f"Molecular Mass (kg): {mw / (avogadro * 1000):.4e} kg")