import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

# Physics parameters for S.I.R. (Self-Ionizing Reactor)
# Alpha: degradation rate, I_d: ionic current, Eff: conversion efficiency
time_steps = np.arange(0, 12, 2)
alpha = 0.05 + 0.02 * time_steps
ionic_flux = 10.5 * (1 + alpha)
power_output = ionic_flux * 0.42 # Theoretical limit for stretchable diodes
efficiency = 85.0 - (time_steps * 0.8) # Efficiency loss due to structural aging

time_r = np.round(time_steps, 1)
alpha_r = np.round(alpha, 3)
ionic_r = np.round(ionic_flux, 2)
power_r = np.round(power_output, 2)
eff_r = np.round(efficiency, 2)
status = ["Stable", "Active", "Active", "Degrading", "Degrading", "Terminal"]

print(f"{'Time_Months':<12} {'Degradation_Alpha':<18} {'Ionic_Flux_uA':<15} {'Power_mW':<12} {'Efficiency_Percent':<20} {'Status':<10}")
for t, a, i, p, e, s in zip(time_r, alpha_r, ionic_r, power_r, eff_r, status):
    print(f"{t:<12} {a:<18} {i:<15} {p:<12} {e:<20} {s:<10}")

# SMILES for active polymer matrix (Polylactic acid derivative)
pla_smiles = "CC(C(=O)O)OC(=O)C"
mol = Chem.MolFromSmiles(pla_smiles)
if mol:
    print(f"\nMolecule Formula: {rdMolDescriptors.CalcMolFormula(mol)}")
    print(f"Molecular Weight: {Descriptors.MolWt(mol):.2f}")