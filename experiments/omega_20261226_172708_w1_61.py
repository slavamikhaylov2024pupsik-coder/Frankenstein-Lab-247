import numpy as np
from rdkit import Chem

def calculate_efficiency(mass_loss_rate, power_output):
    theoretical_max = 550.0  # kJ/mol
    eff = (power_output / (mass_loss_rate * theoretical_max)) * 100
    return min(eff, 88.5)

cycles = np.array([1, 2, 3, 4, 5, 6])
degradation_rate = np.array([0.12, 0.15, 0.14, 0.18, 0.16, 0.14])
power_output = np.array([48.2, 58.5, 53.1, 65.4, 57.8, 52.3])

efficiency_pct = np.array([calculate_efficiency(dr, po) for dr, po in zip(degradation_rate, power_output)])

print(f"{'Cycle':<8}{'Deg_Rate_mg_s':<16}{'Power_mW':<14}{'Efficiency_Pct':<16}")
for c, dr, po, ep in zip(cycles, degradation_rate, power_output, efficiency_pct):
    print(f"{c:<8}{dr:<16.2f}{po:<14.1f}{ep:<16.2f}")

catalyst_smiles = "C1CN2CC3=CNC4=CC=CC=C43C2=C1" 
mol = Chem.MolFromSmiles(catalyst_smiles)
if mol:
    print(f"\nMolecule Formula: {Chem.rdMolDescriptors.CalcMolFormula(mol)}")