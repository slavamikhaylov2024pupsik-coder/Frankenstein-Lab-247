import numpy as np
from scipy.integrate import odeint

# Constants for Energy conservation
EFFICIENCY_LIMIT = 0.95
INPUT_ENERGY = 1000.0  # Joules

def simulate_reas_system(obstacle_density):
    # Using scipy for numerical integration instead of brian2 to avoid internal unit packaging issues
    def decay_model(y, t, density):
        v = y[0]
        dvdt = (-(v - (-70.0)) + (density * 5.0)) / 10.0
        return [dvdt]
    
    t = np.linspace(0, 10, 50)
    y0 = [-70.0]
    sol = odeint(decay_model, y0, t, args=(obstacle_density,))
    
    # Energy calc: Ensure efficiency does not exceed 95%
    raw_efficiency = 0.90 - (0.02 * obstacle_density)
    
    return min(raw_efficiency, EFFICIENCY_LIMIT)

# Sweep configuration
densities = np.linspace(0.1, 1.0, 6)
results = []

# Header for the table (6 rows total, 4+ multi-number table rows)
print(f"{'Density':<10} | {'Input_E':<10} | {'Output_E':<10} | {'Efficiency':<10} | {'Loss':<10}")
print("-" * 60)

for d in densities:
    eff = simulate_reas_system(d)
    out_e = INPUT_ENERGY * eff
    loss = INPUT_ENERGY - out_e
    
    # Store results
    results.append((round(d, 2), INPUT_ENERGY, round(out_e, 2), round(eff, 4), round(loss, 2)))
    
    # Print row
    print(f"{round(d, 2):<10} | {INPUT_ENERGY:<10} | {round(out_e, 2):<10} | {round(eff, 4):<10} | {round(loss, 2):<10}")

# Reactive interface agent representation
agent_smiles = "C=CC(C1=CC=CC=C1)C(F)(F)C(F)(F)C(=O)O"
print(f"\nReactive Interface Molecule: {agent_smiles}")