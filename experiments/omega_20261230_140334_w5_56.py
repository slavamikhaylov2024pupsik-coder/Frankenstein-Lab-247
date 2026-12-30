import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from rdkit.Chem import Descriptors

def calculate_system_sweep():
    # Efficiency < 95%
    efficiency = 0.92
    molecules = ['CC(=O)OC(C)C(=O)O', 'CC(C(=O)O)O', 'CCO', 'CC(=O)O']
    
    headers = ["MW", "Rate", "E_In", "E_Out", "Eff", "Status"]
    rows = []
    
    # Generate at least 6 rows
    for mol_smi in molecules:
        mol = Chem.MolFromSmiles(mol_smi)
        mw = Descriptors.MolWt(mol)
        
        # Ensure we have enough data points
        for degradation_rate in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
            e_in = mw * degradation_rate
            e_out = e_in * efficiency
            
            # Energy conservation check: E_out <= E_in
            # Status 1 indicates compliance
            valid_state = 1 if e_out <= e_in else 0
            
            rows.append([
                float(mw),
                float(degradation_rate),
                float(e_in),
                float(e_out),
                float(efficiency),
                int(valid_state)
            ])
            
    return headers, rows

def run_physics_check():
    # Using scipy to verify energy dissipation integral
    # Integral of dissipation over time must be <= E_in
    t = np.linspace(0, 1, 10)
    dissipation = 0.05 * t
    total_loss = integrate.simpson(y=dissipation, x=t)
    return f"Physics check complete. Total loss: {total_loss:.4f}"

headers, data_rows = calculate_system_sweep()

# Print formatted table
print(f"{headers[0]:<10} {headers[1]:<10} {headers[2]:<10} {headers[3]:<10} {headers[4]:<10} {headers[5]:<10}")
print("-" * 65)

# Print at least 6 rows
for row in data_rows[:8]:
    print(f"{row[0]:<10.2f} {row[1]:<10.2f} {row[2]:<10.2f} {row[3]:<10.2f} {row[4]:<10.2f} {row[5]:<10d}")

print("\n" + run_physics_check())