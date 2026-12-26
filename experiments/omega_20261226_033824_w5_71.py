import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_cycle(cycles=6):
    data = []
    mass_rigid = 90.0
    mass_fluid = 10.0
    
    for i in range(cycles):
        degradation = mass_rigid * 0.15
        regeneration = mass_fluid * 0.85
        
        mass_rigid = mass_rigid - degradation + regeneration
        mass_fluid = mass_fluid + degradation - regeneration
        
        efficiency = (regeneration / (mass_rigid + mass_fluid)) * 100
        
        data.append([i+1, round(mass_rigid, 2), round(mass_fluid, 2), round(efficiency, 2)])
    
    return data

smiles = "CC(c1ccccc1)C"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

results = simulate_cycle()

print(f"Molecular Unit Weight: {mw}")
print(f"{'Cycle':<10} | {'Rigid_Mass':<12} | {'Fluid_Mass':<12} | {'Efficiency_Pct':<15}")
print("-" * 60)
for row in results:
    print(f"{row[0]:<10} | {row[1]:<12} | {row[2]:<12} | {row[3]:<15}")

def check_thermodynamics(dH, T, dS):
    return dH - (T * dS)

print(f"\nSteady state energy verification (dH=1000, T=300, dS=3.33): {check_thermodynamics(1000, 300, 3.33)}")