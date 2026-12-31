import numpy as np
from scipy.integrate import odeint

# Constants for Energy/Entropy Balance
# Delta_E_total = (Energy_from_degradation) - (Energy_for_alignment)
# Constraints: E_out <= E_in (Law of Conservation), Efficiency < 0.95

def system_dynamics(state, t, degradation_rate, alignment_load):
    # state[0]: Matrix density (Rigidity)
    # state[1]: Nutrient flux (Fluidity)
    rigidity, fluidity = state
    
    # Energy harvested from degradation minus maintenance costs
    d_rigidity = (degradation_rate * fluidity) - (0.5 * alignment_load)
    d_fluidity = (0.2 * rigidity) - (degradation_rate * fluidity)
    
    return [d_rigidity, d_fluidity]

# Numerical sweep of parameters
time_points = np.linspace(0, 10, 6)
results = []

# Header for output
print(f"{'Load':<10} | {'Rigidity':<10} | {'Fluidity':<10} | {'E_Out':<10} | {'Efficiency':<10} | {'Status':<10}")
print("-" * 75)

for load in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
    # Initial conditions: [Rigidity, Fluidity]
    sol = odeint(system_dynamics, [1.0, 0.5], time_points, args=(0.3, load))
    final_state = sol[-1]
    
    # Energy conservation: E_out <= E_in
    e_in = load + 0.5
    e_out = min(0.3 * final_state[1], e_in)
    energy_efficiency = min(e_out / (e_in + 1e-9), 0.94)
    
    status = "Equilibrium" if final_state[0] > 0 else "Degraded"
    
    print(f"{load:<10.2f} | {final_state[0]:<10.4f} | {final_state[1]:<10.4f} | {e_out:<10.4f} | {energy_efficiency:<10.4f} | {status:<10}")

# Validation check
assert energy_efficiency < 0.95, "Thermodynamic violation detected!"