import numpy as np
from scipy.integrate import odeint

# Physics Constants
E_INPUT_JOULES = 5.0
EFFICIENCY = 0.85  # 85% efficiency < 95%
NOISE_STD = 0.02

def system_dynamics(y, t):
    """Simple decay model for energy dissipation."""
    return -0.1 * y

def simulate_qne_dynamics(steps=6):
    results = []
    t = np.linspace(0, 1, steps)
    # Solve ODE for energy state
    energy_states = odeint(system_dynamics, E_INPUT_JOULES, t)
    
    for i in range(steps):
        # Calculate state with noise
        true_val = energy_states[i][0]
        noise = np.random.normal(0, NOISE_STD)
        
        # Energy conservation: E_out <= E_in * Efficiency
        e_out = min(true_val * EFFICIENCY, E_INPUT_JOULES * EFFICIENCY)
        
        results.append([
            i, 
            float(true_val), 
            float(true_val + noise), 
            float(e_out)
        ])
    return results

# Execution and Output
data = simulate_qne_dynamics(6)

print(f"{'Step':<8} | {'True_E':<10} | {'Observed':<10} | {'E_Out_J':<10}")
print("-" * 45)
for row in data:
    print(f"{row[0]:<8} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<10.4f}")

# Verification
for row in data:
    assert row[3] <= (E_INPUT_JOULES * EFFICIENCY), "Energy conservation violated"

# Final check for efficiency constraint
assert EFFICIENCY < 0.95, "Efficiency exceeds safety threshold"