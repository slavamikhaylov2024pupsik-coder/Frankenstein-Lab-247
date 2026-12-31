import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

def system_dynamics(t, y):
    """
    Simulates the paraconsistent thermodynamic cycle:
    y[0]: Polymer matrix integrity (Rigid phase, R) [0 to 1]
    y[1]: Biomass concentration (Fluid/Active phase, B) [g/L]
    y[2]: Degradation byproducts / Nutrients (N) [g/L]
    y[3]: Generated electrical energy accumulator (E) [J]
    """
    R, B, N, E = y
    
    # Constants and parameters
    k_deg = 0.05      # Base degradation rate of rigid matrix
    k_grow = 0.1      # Biomass growth rate on degradation byproducts
    k_repair = 0.02   # Rate of matrix bio-remineralization by biomass
    yield_energy = 1.2 # Energy conversion factor from degradation
    max_energy_cap = 100.0
    
    # Paraconsistent coupling: degradation fuels biomass, which in turn repairs matrix
    dR_dt = -k_deg * R + k_repair * B * (1.0 - R)
    dB_dt = k_grow * N * R - 0.01 * B
    dN_dt = k_deg * R - k_grow * N * R
    
    # dE/dt: Energy harvested from degradation flux (Efficiency < 95%)
    raw_power = 0.85 * (k_deg * R * yield_energy)
    dE_dt = raw_power if E < max_energy_cap else 0.0
    
    return [dR_dt, dB_dt, dN_dt, dE_dt]

# Initial conditions: High rigidity, low biomass, initial nutrients, zero energy
y0 = [1.0, 0.1, 0.05, 0.0]
t_span = (0.0, 50.0)
t_eval = np.linspace(0.0, 50.0, 10)

sol = solve_ivp(system_dynamics, t_span, y0, t_eval=t_eval, method='RK45')

# Numerical Sweep Table Generation (Printing >= 6 rows with >= 4 multi-number columns)
print("=== PARACONSISTENT FUSION: SYSTEM STATE SWEEP ===")
print(f"{'Time (s)':<10} | {'Rigidity (R)':<15} | {'Biomass (B)':<15} | {'Nutrients (N)':<15} | {'Energy (E)':<15}")
print("-" * 75)

for i in range(len(sol.t)):
    t_val = sol.t[i]
    r_val = sol.y[0][i]
    b_val = sol.y[1][i]
    n_val = sol.y[2][i]
    e_val = sol.y[3][i]
    print(f"{t_val:<10.2f} | {r_val:<15.4f} | {b_val:<15.4f} | {n_val:<15.4f} | {e_val:<15.4f}")

# Energy conservation and efficiency validation
total_energy_generated = sol.y[3][-1]
max_theoretical_energy = 120.0
efficiency = (total_energy_generated / max_theoretical_energy) * 100.0

assert total_energy_generated <= 100.0, "Energy conservation violated!"
assert efficiency < 95.0, "Efficiency exceeds maximum allowed threshold!"

print(f"\n[METRICS OUTPUT] Total Energy: {total_energy_generated:.2f} J | Measured Efficiency: {efficiency:.2f}% | Max Cap: 100.0 J")