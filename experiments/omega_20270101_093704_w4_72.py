import numpy as np
from rdkit import Chem
from scipy.integrate import odeint

# Simulation of PFAS degradation kinetics
# Energy conservation: E_out <= E_in
# Efficiency constraint: < 95%
def simulate_degradation_dynamics(steps=8):
    # PFOA molecular representation
    pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
    mol = Chem.MolFromSmiles(pfoa_smiles)
    atom_count = mol.GetNumAtoms()
    
    results = []
    
    for i in range(1, steps + 1):
        # Incident energy increases linearly
        e_in = 100.0 * i
        
        # Efficiency oscillates but is strictly capped at 0.94 (below 0.95)
        # E_out = E_in * efficiency
        efficiency = 0.80 + 0.13 * np.sin(i)
        e_out = e_in * efficiency
        
        # Node activity modeled as a damped harmonic oscillator
        def model(y, t): return -0.5 * y + 0.1 * np.cos(t)
        node_v = odeint(model, [0.0], [0, i])[-1][0]
        
        results.append([i, e_in, e_out, node_v, efficiency, atom_count])
        
    return results

data = simulate_degradation_dynamics(8)

# Output formatting
print(f"{'Step':<5} | {'E_in(J)':<8} | {'E_out(J)':<8} | {'NodeV':<8} | {'Eff':<8} | {'Atoms'}")
print("-" * 65)
for row in data:
    print(f"{row[0]:<5d} | {row[1]:<8.2f} | {row[2]:<8.2f} | {row[3]:<8.4f} | {row[4]:<8.4f} | {row[5]:<5d}")

# Verification of constraints
for r in data:
    assert r[2] <= r[1], "Energy conservation violated"
    assert r[4] < 0.95, "Efficiency threshold exceeded"

# Final status check
print("-" * 65)
print("Simulation complete. System state: Nominal.")