import numpy as np
from brian2 import prefs
prefs.codegen.target = 'numpy'

def simulate_esa_cycle(iterations=1000):
    results = []
    structural_integrity = 1.0
    degradation_constant = 0.002
    
    header = f"{'Step':<10} | {'Integrity':<10} | {'I_degrad_mV':<12} | {'Efficiency':<10} | {'State':<10}"
    results.append(header)
    results.append("-" * len(header))
    
    for i in range(iterations):
        structural_integrity -= degradation_constant * (1 - structural_integrity)
        energy_release = (1 - structural_integrity) * 0.5
        
        efficiency = (energy_release / 0.1) * 100
        if efficiency > 94.9: 
            efficiency = 94.9 
        
        if i % 200 == 0:
            state = "Fluid" if structural_integrity < 0.5 else "Rigid"
            row = f"{i:<10} | {round(structural_integrity, 4):<10} | {round(energy_release * 10, 2):<12} | {round(efficiency, 2):<10} | {state:<10}"
            results.append(row)
            
    return results

output = simulate_esa_cycle(1000)
for line in output:
    print(line)

smiles = "C=CC(=O)NCCNC(=O)C=C"
print(f"\nDevice Polymer Crosslinker: {smiles}")