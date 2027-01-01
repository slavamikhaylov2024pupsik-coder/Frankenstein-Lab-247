import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors

# Constants for Energy Conservation
E_INPUT_MAX = 500.0  
EFFICIENCY = 0.92    

def simulate_system(stimulus_range):
    # RDKit molecular energy potential calculation
    mol = Chem.MolFromSmiles('CC1=C(C=C(C=C1[N+](=O)[O-])[N+](=O)[O-])[N+](=O)[O-]')
    energy_density = Descriptors.MolWt(mol) * 0.05 
    
    results = []
    for s in stimulus_range:
        # Energy conservation: E_out = E_in * efficiency
        e_in = s * energy_density
        e_out = e_in * EFFICIENCY
        
        # Clamp to E_INPUT_MAX to obey conservation law
        if e_out > E_INPUT_MAX:
            e_out = E_INPUT_MAX
            
        ratio = e_out / e_in if e_in > 0 else 0
        results.append([s, e_in, e_out, ratio])
    return results

# Sweep Table Execution
stim_range = np.linspace(1, 6, 6)
data = simulate_system(stim_range)

# Print Header
print(f"{'Stimulus':<10} | {'E_In(J)':<10} | {'E_Out(J)':<10} | {'Ratio':<10}")
print("-" * 50)

# Print 6 rows of data
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.4f}")

# Verification: E_out <= E_in
for r in data:
    assert r[2] <= r[1], "Energy conservation violated"
    assert r[3] <= 0.95, "Efficiency exceeds 95% limit"

# Final status check
print("-" * 50)
print("Simulation complete. System state: Operational.")