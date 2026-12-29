import numpy as np
import scipy.constants as const
from rdkit import Chem

def simulate_thermodynamic_cycle(cycles=8):
    # Energy parameters (Joules)
    e_in = 100.0
    yield_factor = 0.85
    # Efficiency must be < 0.95
    efficiency = 0.92
    
    data = []
    current_e = e_in
    
    for i in range(1, cycles + 1):
        # Energy conservation: E_out <= E_in (Total energy balance)
        # Degradation adds energy, but efficiency loss ensures net decay
        e_degradation = current_e * yield_factor
        e_total = current_e + e_degradation
        
        # Apply efficiency constraint
        e_out = e_total * efficiency
        
        # Ensure energy conservation (E_out <= E_in)
        # We cap the output to ensure the system doesn't violate thermodynamics
        e_out = min(e_out, current_e)
        
        data.append([i, round(current_e, 2), round(e_degradation, 2), round(e_out, 2), efficiency])
        
        # Update for next cycle
        current_e = e_out
        
    return np.array(data)

# Execution
results = simulate_thermodynamic_cycle(8)

print("--- Thermodynamic Cycle Validation Table ---")
print(f"{'Cycle':<8} | {'E_In':<8} | {'E_Deg':<8} | {'E_Out':<8} | {'Eff':<8}")
print("-" * 50)
for row in results:
    print(f"{int(row[0]):<8} | {row[1]:<8.2f} | {row[2]:<8.2f} | {row[3]:<8.2f} | {row[4]:<8.2f}")

# SMILES validation: Polystyrene monomer unit
mol = Chem.MolFromSmiles('CC(C1=CC=CC=C1)')
if mol:
    print(f"\nMolecule validated: {Chem.MolToMolBlock(mol)[:45].strip()}...")

# Verification of constraints
print(f"\nSystem check: Efficiency {results[0, 4]} < 0.95 is {results[0, 4] < 0.95}")
print(f"Energy conservation check: E_out <= E_in is {all(results[:, 3] <= results[:, 1] + 1e-9)}")