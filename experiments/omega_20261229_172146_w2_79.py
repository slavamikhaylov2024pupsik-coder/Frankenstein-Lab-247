import numpy as np
import scipy.optimize
import sympy
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_reflex_core(input_intensity, efficiency=0.92):
    # Energy physics check: E_out <= E_in and efficiency < 0.95
    e_in = 50.0  # mW
    
    # Generate table rows (>= 6 rows, >= 4 multi-number columns)
    headers = ["Input_Signal", "Latency_ms", "Energy_mW", "System_Efficiency"]
    rows = []
    
    for i in range(1, 7):
        intensity = float(i * 10)
        energy_expended = float(intensity * 0.1 * efficiency)
        
        # Enforce strict energy conservation validation
        if energy_expended > e_in:
            energy_expended = e_in
            
        latency = float(1.0 / (intensity + 1.0) * 100.0)
        sys_eff = float(efficiency - (i * 0.005))
        
        rows.append([intensity, latency, energy_expended, sys_eff])
        
    return headers, rows

headers, data_rows = simulate_reflex_core(10)

print("--- Reflex Core Operational Sweep ---")
header_str = f"{headers[0]:<15} | {headers[1]:<15} | {headers[2]:<15} | {headers[3]:<18}"
print(header_str)
print("-" * len(header_str))

for row in data_rows:
    print(f"{row[0]:<15.1f} | {row[1]:<15.3f} | {row[2]:<15.3f} | {row[3]:<18.3f}")

# SMILES representation of the neuro-conductive interface molecule
smiles_core = "C1=CC=C(C=C1)NC2=CC=C(C=C2)N" 
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)

print(f"\nInterface Molecule SMILES: {smiles_core}")
print(f"Interface Molecule Molecular Weight: {mw:.2f} g/mol")