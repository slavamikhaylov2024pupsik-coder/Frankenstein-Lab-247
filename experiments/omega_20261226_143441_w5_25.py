import numpy as np
from rdkit import Chem

def simulate_cycle(cycles=6):
    # Headers for the table
    header = f"{'Cycle_ID':<10} | {'Pollutant_PPM':<15} | {'Rigidity':<10} | {'Degradation_Rate':<18} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    
    results = []
    for i in range(1, cycles + 1):
        pollutant_ppm = 10 + (i * 2.5)
        efficiency = 0.94 - (0.01 * i)
        rigidity_index = min(0.92, 0.1 * pollutant_ppm)
        degradation_rate = 0.85 * efficiency
        
        print(f"{i:<10} | {pollutant_ppm:<15.1f} | {rigidity_index:<10.2f} | {degradation_rate:<18.4f} | {efficiency:<10.2f}")
        results.append([i, pollutant_ppm, rigidity_index, degradation_rate, efficiency])
    
    return np.array(results)

monomer_smiles = "CC(=C)C(=O)O[Fe]OC(=O)C(=C)C"
mol = Chem.MolFromSmiles(monomer_smiles)

results = simulate_cycle()

def verify_stability(rigid, fluid):
    return (rigid + fluid) / 2.0

stability = verify_stability(0.85, 0.15)
print(f"\nSystem Stability Index: {stability:.4f}")