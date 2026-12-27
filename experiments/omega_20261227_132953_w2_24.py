import numpy as np
import sympy as sp

# Model: Spiking response to PFAS adsorption density
# Contradiction: Material mass loss (degradation) drives synaptic weight growth
def simulate_cycle(degradation_rate):
    # Synaptic potential linked to pollutant breakdown using symbolic math
    t = sp.symbols('t')
    potential_func = sp.exp(-degradation_rate * t)
    # Evaluate at t=1
    potential = float(potential_func.subs(t, 1))
    synaptic_weight = 1.0 - potential
    efficiency = 1.0 - (degradation_rate * 0.5)
    return synaptic_weight, efficiency

degradations = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
results = []

for d in degradations:
    weights, eff = simulate_cycle(d)
    results.append({
        "Degradation_Index": d,
        "Synaptic_Gain": round(weights, 4),
        "Control_Precision_mm": round(1.5 + d * 10, 2),
        "Energy_Harvest_J": round(d * 0.85, 4),
        "System_Efficiency": round(eff * 100, 2)
    })

# Print table manually
header = f"{'Degradation':<12} | {'Synaptic':<10} | {'Precision':<10} | {'Energy':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row['Degradation_Index']:<12} | {row['Synaptic_Gain']:<10} | {row['Control_Precision_mm']:<10} | {row['Energy_Harvest_J']:<10} | {row['System_Efficiency']:<10}")

# SMILES representation of the sacrificial polymer backbone
smiles_matrix = "CC(c1ccccc1)CC(c2ccccc2)CC(c3ccccc3)C(C(=O)O)F"
print(f"\nSacrificial Molecule SMILES: {smiles_matrix}")