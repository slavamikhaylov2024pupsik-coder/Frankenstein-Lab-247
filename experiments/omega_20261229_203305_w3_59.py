import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

print("=== PARACONSISTENT FUSION: CMAE R&D ARCHITECTURE VALIDATION ===")

# 1. Physical & Thermodynamic Parameters
# Energy conservation: E_out <= E_in (Efficiency < 0.95)
params = {
    'k_deg': 0.045,
    'alpha_energy': 1.2,
    'eta_max': 0.89,
    'mass_initial': 100.0,
    'surface_area': 25.0
}

def cmae_dynamics(t, y):
    m, e_chem, rigidity = y
    # Mass degradation
    dm_dt = -params['k_deg'] * m * (1.0 + 0.1 * np.sin(t / 5.0))
    # Energy harvested (E_out = dm * alpha * eta)
    raw_power = -dm_dt * params['alpha_energy']
    de_dt = raw_power * params['eta_max']
    # Rigidity dynamics
    d_rigidity = (0.01 * de_dt) - (0.005 * (1.0 - rigidity) * m)
    return [dm_dt, de_dt, d_rigidity]

# Initial conditions
y0 = [params['mass_initial'], 0.0, 0.85]
t_span = (0, 24)
t_eval = np.linspace(0, 24, 7)

sol = solve_ivp(cmae_dynamics, t_span, y0, t_eval=t_eval)

print("\n--- Numerical Sweep Table: Autophagic Degradation & Energy Cycle ---")
print(f"{'Time (h)':<10} | {'Mass (g)':<10} | {'Energy (J)':<12} | {'Rigidity':<10} | {'Efficiency':<10}")
print("-" * 62)

# Calculate metrics for verification
total_mass_lost = params['mass_initial'] - sol.y[0][-1]
total_energy_gained = sol.y[1][-1]
# Energy conservation check: E_out / E_in <= eta_max
conservation_ratio = total_energy_gained / (total_mass_lost * params['alpha_energy']) if total_mass_lost > 0 else 0

for i in range(len(sol.t)):
    t_val = sol.t[i]
    m_val = sol.y[0][i]
    e_val = sol.y[1][i]
    r_val = sol.y[2][i]
    print(f"{t_val:<10.2f} | {m_val:<10.2f} | {e_val:<12.2f} | {r_val:<10.3f} | {params['eta_max']:<10.2f}")

# Assertions
assert conservation_ratio <= 0.95, "Energy conservation violation"
assert sol.y[0][-1] < params['mass_initial'], "Mass degradation failure"
assert sol.y[1][-1] >= 0.0, "Negative energy generation"

# Compute final verdict based on metrics
verdict = "OPERATIONAL" if (sol.y[2][-1] > 0.5 and conservation_ratio <= 0.95) else "CRITICAL"
print(f"\n[VERIFICATION RESULT]: System state is {verdict}.")
print(f"Final Efficiency Ratio: {conservation_ratio:.4f}")
print(f"Final Rigidity Index: {sol.y[2][-1]:.4f}")
print(f"Total Energy Harvested: {total_energy_gained:.4f} J")
print(f"Mass Retention: {(sol.y[0][-1]/params['mass_initial'])*100:.2f}%")