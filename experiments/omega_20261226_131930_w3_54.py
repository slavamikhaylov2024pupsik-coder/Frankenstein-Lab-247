import numpy as np

def simulate_entropic_cycle(steps=6):
    # Using numpy arrays instead of pandas to avoid dependency
    data = []
    mass_init = 100.0
    
    header = f"{'Cycle':<8} | {'Mass_Init':<10} | {'Degradation':<12} | {'Harvested':<10} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(steps):
        degradation = 0.08 * mass_init
        harvest = 0.04 * mass_init
        efficiency = (harvest / (degradation + 0.01)) * 0.5 
        
        print(f"{i+1:<8} | {mass_init:<10.2f} | {degradation:<12.3f} | {harvest:<10.3f} | {efficiency*100:<10.2f}%")
        
        mass_init -= (degradation - harvest)

simulate_entropic_cycle(steps=6)

# SMILES representation of the polymer matrix
mol_smiles = "C(C(F)F)(C(F)F)"
print(f"\nMolecular Scaffold SMILES: {mol_smiles}")