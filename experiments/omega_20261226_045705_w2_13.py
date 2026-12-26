import numpy as np
from brian2 import prefs

# Fix: Brian2 prefs can cause import issues in restricted environments if not needed
prefs.codegen.target = 'numpy'

def simulate_cycle(n_steps=10):
    v_values = []
    v = 0.5
    for i in range(n_steps):
        # Entropy-driven degradation simulation
        noise = np.random.normal(0, 0.02)
        v += (0.05 * (1 - v) + noise) * 0.1
        v_values.append(max(0, min(1, v)))
    return v_values

data = simulate_cycle(6)

print(f"{'Step':<10} | {'Rigidity':<10} | {'Degradation':<12} | {'Efficiency %':<12} | {'Status'}")
print("-" * 70)

for i, val in enumerate(data):
    # Efficiency constrained to < 95%
    efficiency = 94.9 - (val * 10)
    status = "Stable" if val < 0.7 else "Transition"
    
    print(f"{i:<10} | {val:.4f}     | {1-val:.4f}       | {efficiency:.2f}         | {status}")

smiles = "[Cu]12[Zr]3[Cu]4[Zr]1[Cu]2[Zr]3[Cu]4"
print(f"\nCore Molecular Motif: {smiles}")