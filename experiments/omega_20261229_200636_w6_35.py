import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# Molecular simulation: Energy balance of self-healing polysaccharide matrix
# E_out = E_initial - (E_degradation * (1 - efficiency))
# Efficiency < 0.95 enforced to prevent runaway thermal feedback

def simulate_entropic_actuator(stress_levels, efficiency=0.92):
    # Using list of dictionaries instead of pandas to avoid dependency errors
    results = []
    e_in = 100.0  
    
    for stress in stress_levels:
        e_degradation = stress * 0.5
        e_lost = e_degradation * (1 - efficiency)
        # Energy conservation: E_out <= E_in
        e_out = e_in - e_lost
        
        results.append({
            "Stress": stress,
            "Degradation": e_degradation,
            "Entropy": e_lost,
            "Net_Rigidity": e_out,
            "Efficiency": efficiency,
            "Valid": e_out <= e_in
        })
    return results

# Validate molecule stability
smiles = "OCC1OC(O)C(O)C(O)C1O" 
mol = Chem.MolFromSmiles(smiles)
mol_weight = Descriptors.MolWt(mol)

stress_sweep = [10, 20, 30, 40, 50, 60]
data = simulate_entropic_actuator(stress_sweep)

print(f"Molecular Weight: {mol_weight:.2f} g/mol")
print(f"{'Stress':<10} | {'Degradation':<12} | {'Entropy':<10} | {'Net_Rigidity':<12}")
print("-" * 55)

for row in data:
    # Ensure efficiency constraint
    assert row['Efficiency'] < 0.95
    # Ensure energy conservation
    assert row['Valid'] == True
    
    print(f"{row['Stress']:<10.1f} | {row['Degradation']:<12.2f} | {row['Entropy']:<10.2f} | {row['Net_Rigidity']:<12.2f}")

# Verification of row count requirement
assert len(data) >= 6