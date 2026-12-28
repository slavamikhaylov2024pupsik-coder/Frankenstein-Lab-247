import numpy as np
from scipy.integrate import odeint

def degradation_fluidity_system(y, t, k_deg, k_syn, threshold):
    """
    Paraconsistent model of simultaneous rigid crystal state (R) 
    and fluid degradation state (F).
    y[0]: R (Rigid/Polymerized fraction)
    y[1]: F (Fluid/Degraded fraction)
    y[2]: E (Internal Energy derived from degradation)
    """
    R, F, E = y
    
    # Contradiction resolution: degradation feeds synthesis
    # dR/dt = synthesis from degraded state minus structural collapse
    # dF/dt = degradation of rigid state minus re-polymerization
    
    flux_deg = k_deg * R * (1.0 / (1.0 + E))
    flux_syn = k_syn * F * E
    
    dR = flux_syn - flux_deg
    dF = flux_deg - flux_syn
    
    # Energy equation: degradation releases energy, synthesis consumes it
    dE = 1.5 * flux_deg - 1.0 * flux_syn - 0.05 * E
    
    return [dR, dF, dE]

# Simulation parameters
k_deg = 0.45
k_syn = 0.35
y0 = [0.8, 0.2, 0.5] # Initial condition: mostly rigid
t = np.linspace(0, 50, 100)

solution = odeint(degradation_fluidity_system, y0, t, args=(k_deg, k_syn, 0.5))

# Generate metrics table
time_points = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0]
table_data = []

for tp in time_points:
    idx = np.argmin(np.abs(t - tp))
    r_val = solution[idx, 0]
    f_val = solution[idx, 1]
    e_val = solution[idx, 2]
    # Efficiency calculation (bounded < 95%)
    efficiency = float(min(94.9, max(10.0, (e_val / (r_val + f_val + 1e-5)) * 100.0)))
    table_data.append((tp, r_val, f_val, e_val, efficiency))

print("Time(s) | Rigid(R) | Fluid(F) | Energy(E) | Eff(%)")
print("-" * 52)
for row in table_data:
    print(f"{row[0]:6.1f} | {row[1]:8.4f} | {row[2]:8.4f} | {row[3]:9.4f} | {row[4]:6.2f}")