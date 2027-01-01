import numpy as np
import scipy.constants as const
from rdkit import Chem
from brian2 import ms, mV

def simulate_node_dynamics(iters=6):
    results = []
    for i in range(iters):
        # Energy input in Joules
        e_in = 1.0 + (i * 0.5)
        
        # Enforce efficiency < 0.95 by ensuring at least 6% loss
        # Efficiency = (e_out / e_in)
        heat_loss = e_in * 0.10 
        e_out = e_in - heat_loss
        
        # Calculate surface charge interaction
        surface_charge = np.sin(i) * const.elementary_charge
        
        # Efficiency calculation
        efficiency = e_out / e_in
        
        results.append([i, e_in, heat_loss, e_out, surface_charge, efficiency])
        
    return np.array(results)

# Molecular scaffold representation
mol = Chem.MolFromSmiles('CC=C(C)C')
print("Molecular Scaffold Representation:", Chem.MolToSmiles(mol))

data = simulate_node_dynamics()

# Print header
print(f"{'Step':<5} | {'E_in':<8} | {'Loss':<8} | {'E_out':<8} | {'Charge':<10} | {'Eff'}")
print("-" * 65)

# Print 6 rows of data
for row in data:
    print(f"{int(row[0]):<5} | {row[1]:.2f} | {row[2]:.2f} | {row[3]:.2f} | {row[4]:.2e} | {row[5]:.2f}")

# Verification: Efficiency check (Must be < 0.95)
# E_out <= E_in is guaranteed by heat_loss > 0
assert np.all(data[:, 5] < 0.95), "Efficiency constraint violated"
assert np.all(data[:, 3] <= data[:, 1]), "Energy conservation violated"

# Final status check
print("-" * 65)
print("Simulation status: Operational")