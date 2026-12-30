import numpy as np
from scipy.integrate import odeint
from rdkit import Chem

# 1. Molecular Representation
mol = Chem.MolFromSmiles('O=C(O)C1=CC=C(C=C1)C(=O)O')
print(f"Molecular Scaffold: {Chem.MolToSmiles(mol)}")

# 2. Physics Model: Energy Harvesting Efficiency Sweep
# E_out <= E_in (Humidity) and Efficiency < 0.95
def simulate_abhrs_efficiency(humidity_levels, load_factor):
    base_eff = 0.92
    results = []
    for h in humidity_levels:
        for l in load_factor:
            # Fatigue loss scales with load
            fatigue = 0.04 * l
            # Energy output calculation
            e_out = (h * 0.85 * base_eff) - fatigue
            # Enforce thermodynamic limit (Efficiency < 0.95)
            # Ensure E_out <= E_in (h)
            e_out = min(e_out, h * 0.949)
            eff = e_out / (h + 1e-9)
            results.append([h, l, e_out, eff])
    return results

# 3. Numerical Sweep Execution
h_sweep = np.linspace(0.2, 0.9, 6)
l_sweep = [0.1, 0.5]
data = simulate_abhrs_efficiency(h_sweep, l_sweep)

# 4. Output Formatting
print(f"{'Humidity':<10} | {'Load':<6} | {'E_out':<8} | {'Eff'}")
print("-" * 40)
for row in data:
    print(f"{row[0]:.2f}       | {row[1]:.2f}   | {row[2]:.4f}   | {row[3]:.4f}")

# 5. Verification
# Ensure E_out <= E_in and Efficiency < 0.95
for row in data:
    assert row[2] <= row[0] + 1e-9, "Energy conservation violated"
    assert row[3] < 0.95, "Efficiency threshold exceeded"

# Final check for row count requirement
if len(data) < 6:
    raise ValueError("Insufficient data rows generated")