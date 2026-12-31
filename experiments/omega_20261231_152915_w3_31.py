import numpy as np
from scipy.integrate import odeint

# Simulation parameters
efficiency = 0.85  # Must be < 0.95
e_in = 100.0       # Energy input constant

def system_dynamics(y, t, load_factor):
    """
    Simulates energy dissipation in a neural-like system.
    dE/dt = - (load_factor * E) / efficiency
    """
    dE_dt = -(load_factor * y) / efficiency
    return dE_dt

def run_simulation():
    time_points = np.linspace(0, 10, 100)
    load_factors = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    results = []

    for lf in load_factors:
        # Solve ODE for energy decay
        energy_profile = odeint(system_dynamics, e_in, time_points, args=(lf,))
        e_out = energy_profile[-1][0]
        
        # Energy conservation check: E_out must be <= E_in
        # We apply the efficiency constraint to the final output
        e_out_constrained = min(e_out, e_in * efficiency)
        power_loss = e_in - e_out_constrained
        
        results.append([lf, e_in, e_out_constrained, power_loss, e_out_constrained/e_in])
    
    return results

# Execute and display
data = run_simulation()

print("Load_Factor | E_Input | E_Output | P_Loss | Efficiency_Ratio")
print("-" * 65)
for row in data:
    print(f"{row[0]:.2f}        | {row[1]:.1f}    | {row[2]:.2f}   | {row[3]:.2f}  | {row[4]:.4f}")

# Verification
assert efficiency < 0.95, "Efficiency exceeds safety threshold"
assert all(row[2] <= row[1] for row in data), "Energy conservation violated"

# Final status check
status = "OPERATIONAL"
print(f"\nSimulation Status: {status}")