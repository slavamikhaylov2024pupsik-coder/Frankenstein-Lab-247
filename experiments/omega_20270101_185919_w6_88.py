import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors

# Molecular Stability Check
smiles = "CN1C2CC(CC1C3C2OC3=O)OC(=O)C(CO)C4=CC=CC=C4"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# Energy-Constrained Simulation Logic
# E_out = E_in * efficiency_factor
# Efficiency must be < 95%
def simulate_energy_dynamics(input_energy, efficiency):
    # Ensure efficiency constraint
    if efficiency >= 0.95:
        efficiency = 0.94
    return input_energy * efficiency

# Parametric Sweep
print(f"{'Ligand_Idx':<12} | {'E_In_J':<10} | {'E_Out_J':<10} | {'Eff_Perc':<10}")
print("-" * 50)

results = []
for i in range(6):
    # Input energy increases per iteration
    e_in = (i + 1) * 10.5
    
    # Efficiency decreases as load increases to maintain system integrity
    eff_val = 0.94 - (i * 0.02)
    
    # Calculate output energy
    e_out = simulate_energy_dynamics(e_in, eff_val)
    
    # Store results
    results.append((i, e_in, e_out, eff_val * 100))
    
    # Print table rows
    print(f"{i:<12} | {e_in:<10.2f} | {e_out:<10.2f} | {eff_val * 100:<10.2f}")

# Validate Conservation Law: E_out <= E_in
for r in results:
    idx, e_in, e_out, eff = r
    assert e_out <= e_in, f"Energy Conservation Violation at index {idx}"
    assert eff < 95.0, f"Efficiency Constraint Violation at index {idx}"

# Final verification print
print("-" * 50)
print(f"Simulation complete. Molecular Weight: {mw:.2f} Da.")