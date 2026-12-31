import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_energy_dynamics():
    # Energy conservation parameters
    energy_in = 1000.0
    efficiency_limit = 0.94  # Must be < 0.95
    
    # Molecular weight calculation for biocatalyst
    mol = Chem.MolFromSmiles('CC(=O)NC1C(C(C(C(O1)CO)O)O)NC(=O)C')
    base_mw = Descriptors.MolWt(mol)
    
    results = []
    
    # Simulation over 6 steps
    for i in range(6):
        # Dynamic efficiency calculation
        efficiency = 0.80 + (i * 0.02)
        if efficiency > efficiency_limit:
            efficiency = efficiency_limit
            
        # Energy conservation: E_out <= E_in
        energy_out = energy_in * efficiency
        
        # Molecular weight shift simulation
        current_mw = base_mw * (1 + 0.05 * i)
        
        # Store row data
        results.append([i + 1, round(current_mw, 2), round(efficiency, 3), energy_in, round(energy_out, 2)])
        
    return results

def print_table(data):
    header = f"{'Step':<6} | {'Mol_Weight':<12} | {'Efficiency':<10} | {'E_In':<8} | {'E_Out':<8}"
    print(header)
    print("-" * len(header))
    for row in data:
        print(f"{row[0]:<6} | {row[1]:<12} | {row[2]:<10} | {row[3]:<8} | {row[4]:<8}")

# Execute simulation
data_points = simulate_energy_dynamics()
print_table(data_points)

# Final validation of catalyst properties
catalyst = Chem.MolFromSmiles("C1=CC=C(C=C1)O")
if catalyst:
    print(f"\nCatalyst Molecular Weight: {Descriptors.MolWt(catalyst):.2f}")
    print(f"LogP Value: {Descriptors.MolLogP(catalyst):.2f}")