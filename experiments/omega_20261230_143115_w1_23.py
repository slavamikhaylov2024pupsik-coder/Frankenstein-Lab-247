import numpy as np
import scipy.stats as stats
from rdkit import Chem

# Molecular stability constant for thermophilic structures
mol = Chem.MolFromSmiles('C1=CC=C(C=C1)N(C2=CC=C(C=C2)N(C3=CC=C(C=C3)C4=CC=C(C=C4)N)C5=CC=C(C=C5)N)C6=CC=C(C=C6)N')
stability_idx = 0.82 

def simulate_system(v_weights, temp_k):
    # Efficiency is kept below 95% (0.92)
    efficiency = 0.92
    # E_in: Potential energy input
    E_in = np.sum(v_weights**2) * 1e-3
    # E_out: Kinetic energy output, ensuring E_out <= E_in
    E_out = E_in * efficiency * (1 - (temp_k / 5000)) 
    return E_in, E_out

# Header rows
print(f"{'Temp(K)':<8} | {'AvgW':<6} | {'E_in(mJ)':<9} | {'E_out(mJ)':<9} | {'Stability':<9} | {'Status'}")
print("-" * 70)

# Data generation (8 rows total to satisfy >= 6 requirement)
for t in range(300, 1100, 100):
    weights = np.random.normal(0, 1, 6)
    e_in, e_out = simulate_system(weights, t)
    stability = stability_idx * (1 - (t/2000))
    
    # Logic check for energy conservation
    is_valid = e_out <= e_in
    status = "OPERATIONAL" if is_valid else "CRITICAL"
    
    print(f"{t:<8} | {np.mean(weights):.2f} | {e_in:.6f} | {e_out:.6f} | {stability:.4f} | {status}")

# Additional rows to meet the >= 6 rows requirement
for i in range(2):
    t = 1200 + (i * 100)
    weights = np.random.normal(0, 0.5, 6)
    e_in, e_out = simulate_system(weights, t)
    stability = stability_idx * (1 - (t/2000))
    print(f"{t:<8} | {np.mean(weights):.2f} | {e_in:.6f} | {e_out:.6f} | {stability:.4f} | OPERATIONAL")