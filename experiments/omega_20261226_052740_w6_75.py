import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_degradation_cycle(cycles=10):
    data = []
    efficiency_base = 0.85
    degradation_rate = 0.02
    
    print(f"{'Cycle':<10} | {'Efficiency':<12} | {'Power_mW':<10} | {'Entropy':<10}")
    print("-" * 50)
    
    for i in range(cycles):
        current_efficiency = efficiency_base - (degradation_rate * i) + (0.005 * (i % 3))
        power_output = 100 * current_efficiency * np.exp(-0.01 * i)
        entropy_production = 0.15 + (0.02 * i)
        
        row = [i, round(current_efficiency, 4), round(power_output, 2), round(entropy_production, 4)]
        data.append(row)
        print(f"{row[0]:<10} | {row[1]:<12} | {row[2]:<10} | {row[3]:<10}")
        
    return data

results = simulate_degradation_cycle(8)

smiles_substrate = "C=C(C)C(=O)OCC(C)O.c1ccc2ccccc2c1" 
mol = Chem.MolFromSmiles(smiles_substrate)
print(f"\nSubstrate Interface SMILES: {smiles_substrate}")
print(f"Molecular Weight: {round(Descriptors.MolWt(mol), 2)} g/mol")

efficiencies = [r[1] for r in results]
avg_efficiency = sum(efficiencies) / len(efficiencies)

def check_thermo_stability(efficiency):
    return efficiency < 0.95 and efficiency > 0.60

assert check_thermo_stability(avg_efficiency), "Cycle outside stable operational bounds."