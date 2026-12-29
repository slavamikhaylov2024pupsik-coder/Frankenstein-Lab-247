import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

def simulate_system(sweep_range):
    results = []
    efficiency = 0.92 
    
    for input_energy in sweep_range:
        p_loss = input_energy * (1 - efficiency)
        bio_recovery = p_loss * 0.02 
        net_out = (input_energy * efficiency) + bio_recovery
        entropy_gen = p_loss - bio_recovery
        
        results.append((
            round(float(input_energy), 2),
            round(float(p_loss), 2),
            round(float(bio_recovery), 2),
            round(float(net_out), 2),
            round(float(net_out / input_energy), 3),
            round(float(entropy_gen), 2)
        ))
    return results

mol = Chem.MolFromSmiles("C(C(=O)O)N")
if mol:
    formula = rdMolDescriptors.CalcMolFormula(mol)
    print(f"Substrate Formula: {formula}")

sweep = np.linspace(100, 600, 6)
data = simulate_system(sweep)

print(f"{'Input':<10} | {'Loss':<10} | {'Recovery':<10} | {'Net_Out':<10} | {'Eff':<10} | {'Entropy':<10}")
print("-" * 75)

for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.2f} | {row[4]:<10.3f} | {row[5]:<10.2f}")

for row in data:
    assert row[3] <= row[0], "Violation of energy conservation"
    assert row[4] <= 0.95, "Efficiency exceeded 95%"

print("\nSimulation complete. Thermodynamic constraints verified.")