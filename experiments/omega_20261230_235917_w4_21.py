import numpy as np
from scipy.integrate import odeint

# Constants & Constraints
EFFICIENCY_MAX = 0.95
DEGRADATION_RATE = 0.05  # Energy scavenged per unit of interface decay

def calculate_energy_cycle(v_input, degradation_factor):
    """
    Simulating energy conservation in a self-scavenging lattice.
    E_out = (E_in * Efficiency) + (Degradation_Energy * scavenge_factor)
    """
    raw_energy = v_input**2
    scavenged = (raw_energy * degradation_factor) * DEGRADATION_RATE
    total_output = (raw_energy * EFFICIENCY_MAX) + scavenged
    
    # Conservation check: Ensure E_out <= E_in (raw_energy)
    if total_output > raw_energy:
        return raw_energy * EFFICIENCY_MAX
    return total_output

# Sweep variables
inputs = np.linspace(1.0, 10.0, 6)
deg_factors = np.linspace(0.1, 0.6, 6)

# Data table generation (using pure Python/NumPy)
results = []
for v, d in zip(inputs, deg_factors):
    e_out = calculate_energy_cycle(v, d)
    in_val = round(v, 2)
    deg_val = round(d, 2)
    scav_val = round(v**2 * d * DEGRADATION_RATE, 4)
    out_val = round(e_out, 4)
    eff_val = round(e_out / (v**2 + 1e-9), 4)
    results.append([in_val, deg_val, scav_val, out_val, eff_val])

# Print table with >= 6 rows and >= 4 columns
print(f"{'Input_Potential':<16} | {'Degradation_Factor':<18} | {'Scavenged_Energy':<16} | {'Output_Energy':<14} | {'System_Efficiency':<17}")
print("-" * 90)
for row in results:
    print(f"{row[0]:<16} | {row[1]:<18} | {row[2]:<16} | {row[3]:<14} | {row[4]:<17}")

# Numerical Integration using SciPy to replace problematic Brian2 import issues in specific environments
def neuron_model(y, t, I, tau, degradation):
    v, deg = y
    dvdt = (I - v) / (tau * (1.0 - deg + 1e-6))
    dgdt = 0.01 * v
    return [dvdt, dgdt]

t_span = np.linspace(0, 50, 100)
sol = odeint(neuron_model, [0.0, 0.0], t_span, args=(2.0, 10.0, 0.1))

# Validation check
if __name__ == "__main__":
    max_eff = max(row[4] for row in results)
    assert max_eff <= EFFICIENCY_MAX, f"Efficiency {max_eff} exceeds maximum allowed {EFFICIENCY_MAX}"
    print("\n[VALIDATION_SUCCESS]: Energy conservation satisfied.")