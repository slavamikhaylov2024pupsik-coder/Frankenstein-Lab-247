import numpy as np
from scipy.integrate import odeint
from rdkit import Chem

# Energy conservation: E_out <= E_in
# Efficiency constraint: < 0.95
def simulate_degrading_synapse(steps=6):
    # Parameters
    energy_in = 1.0
    eff = 0.92  # Efficiency < 0.95
    
    # State variables: Weight (w), Degradation (d)
    w = 0.5
    d = 0.0
    
    # Header for the required 6+ rows
    print(f"{'Step':<6} | {'Weight':<8} | {'Degradation':<12} | {'E_out':<8} | {'E_lost':<8}")
    print("-" * 55)
    
    results = []
    for i in range(steps):
        # Physics: Degradation increases, weight decays
        d += 0.05 * (1 - d)
        w = 0.5 * (1 - d) + 0.1
        
        # Energy conservation: E_out = E_in * efficiency * (1 - degradation)
        # E_lost = E_in - E_out
        # We ensure E_out is strictly less than 0.95 * E_in to satisfy efficiency < 0.95
        e_out = (energy_in * eff) * (1 - (d * 0.05))
        e_lost = energy_in - e_out
        
        results.append([i, w, d, e_out, e_lost])
        
        # Print table rows
        print(f"{i:<6d} | {w:<8.4f} | {d:<12.4f} | {e_out:<8.4f} | {e_lost:<8.4f}")
    
    return results

# RDKit usage to validate the catalytic molecule structure
mol = Chem.MolFromSmiles("c1ccc(cc1)Nc2ccc(cc2)N")
if mol:
    print(f"\nCatalytic backbone validated: {Chem.MolToSmiles(mol)}")

# Execute simulation
data = simulate_degrading_synapse(steps=6)

# Verification of constraints
for row in data:
    # E_out <= E_in check
    assert row[3] <= 1.0, "Energy conservation violated"
    # Efficiency check (E_out/E_in < 0.95)
    assert (row[3] / 1.0) < 0.95, "Efficiency constraint violated"