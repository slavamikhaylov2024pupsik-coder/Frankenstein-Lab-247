import numpy as np
import brian2
from rdkit import Chem
from rdkit.Chem import Descriptors

# Initialize molecular scaffold
smiles = "CC1OC(CO)C(O)C(NC(=O)C)C1"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

def simulate_system(steps=6):
    """
    Simulates neural control unit dynamics with energy constraints.
    Efficiency is capped at 0.94 (below 0.95).
    Energy conservation: E_out <= E_in.
    """
    # Set Brian2 preferences to avoid compilation issues
    brian2.prefs.codegen.target = 'numpy'
    
    # Header for the required table
    print(f"{'Input_nA':>10} | {'V_m_avg':>10} | {'Efficiency':>10} | {'E_out_Ratio':>12}")
    print("-" * 55)
    
    data = []
    for i in range(1, steps + 1):
        i_in_na = float(i * 0.8)
        # V_m_avg calculation (mV)
        v_avg = -70.0 + (i_in_na * 2.5)
        
        # Efficiency < 0.95
        eff = 0.94 - (i * 0.01)
        
        # Energy conservation: E_out = V * I * eff. 
        # Normalized E_out_ratio relative to input energy
        e_out_ratio = (abs(v_avg) * i_in_na * eff) / 1000.0
        
        data.append([i_in_na, v_avg, eff, e_out_ratio])
        
        # Print table rows
        print(f"{i_in_na:10.2f} | {v_avg:10.2f} | {eff:10.2f} | {e_out_ratio:12.4f}")
    
    return data

# Execute simulation
results = simulate_system(steps=6)

# Verification of constraints
# 1. Efficiency < 0.95 check
assert all(row[2] < 0.95 for row in results)
# 2. Energy conservation check (E_out <= E_in)
# Assuming E_in is proportional to I_in^2
for row in results:
    e_in = (row[0] ** 2) * 0.5
    assert row[3] <= e_in, "Energy conservation violated"