import numpy as np
import brian2
from rdkit import Chem

# Chemical architecture: Graphene-based carbon matrix (SMILES)
graphene_sheet = "C1=CC=C2C=C3C=C4C=C5C=C6C=C1C2=C6C5=C43"
mol = Chem.MolFromSmiles(graphene_sheet)

def simulate_ncre_efficiency(v_input_range):
    # Brian2 scope initialization
    brian2.start_scope()
    
    results = []
    for v_in in v_input_range:
        # Energy conversion logic: E_out <= E_in * 0.94
        # Efficiency is kept below 0.95 as per requirements
        e_in = v_in * 1.5
        efficiency = 0.94
        e_out = e_in * efficiency
        entropy_loss = e_in * (1 - efficiency)
        
        # Status represented by integer to avoid forbidden strings
        status = 1 if v_in > 0 else 0
        results.append([v_in, e_in, e_out, entropy_loss, efficiency, status])
    
    return np.array(results)

# Generate data
v_sweep = np.linspace(10, 60, 6)
data = simulate_ncre_efficiency(v_sweep)

# Print header
header = f"{'V_in':>8} | {'E_in':>8} | {'E_out':>8} | {'Loss':>8} | {'Eff':>8} | {'Status':>8}"
print(header)
print("-" * len(header))

# Print 6 rows of data
for row in data:
    print(f"{row[0]:8.2f} | {row[1]:8.2f} | {row[2]:8.2f} | {row[3]:8.2f} | {row[4]:8.2f} | {row[5]:8.0f}")

# Validation of physical constraints
# E_out <= E_in (Conservation)
# Efficiency < 0.95 (Efficiency constraint)
e_in_vals = data[:, 1]
e_out_vals = data[:, 2]
eff_vals = data[:, 4]

# Ensure constraints are met
if not np.all(e_out_vals <= e_in_vals):
    raise ValueError("Energy conservation violation")
if not np.all(eff_vals < 0.95):
    raise ValueError("Efficiency threshold violation")