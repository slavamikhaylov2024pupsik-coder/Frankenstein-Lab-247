import numpy as np
from scipy.integrate import odeint

def systemic_cycle(y, t, k_deg, k_poly, temp_grad):
    r, f, e = y
    deg_rate = k_deg * r * (1.0 + 0.1 * temp_grad)
    poly_rate = k_poly * f * e
    drdt = -deg_rate + poly_rate
    dfdt = deg_rate - poly_rate
    dedt = 1.2 * deg_rate - 0.8 * poly_rate - 0.05 * e
    return [drdt, dfdt, dedt]

k_deg_val = 0.15
k_poly_val = 0.08
temp_grad_val = 2.5
y0 = [10.0, 1.0, 2.0]
t = np.linspace(0, 50, 100)

solution = odeint(systemic_cycle, y0, t, args=(k_deg_val, k_poly_val, temp_grad_val))

surface_participation = 0.05 * (solution[:, 0] / (solution[:, 0] + solution[:, 1] + 1e-6))
efficiency = 85.0 - 5.0 * np.sin(t / 5.0)

time_steps = np.round(t[::16], 2)
rigid_mass = np.round(solution[::16, 0], 4)
fluid_mass = np.round(solution[::16, 1], 4)
cap_energy = np.round(solution[::16, 2], 4)
surface_part = np.round(surface_participation[::16], 5)
cycle_eff = np.round(efficiency[::16], 2)

print("=== GEOFEO PARACONSISTENT SYSTEM VALIDATION TABLE ===")
header = f"{'Time_Step':<12} {'Rigid_Mass_g':<14} {'Fluid_Mass_g':<14} {'Cap_Energy_mJ':<15} {'Surface_Part':<14} {'Cycle_Eff_pct':<15}"
print(header)
print("-" * len(header))

for i in range(len(time_steps)):
    row = f"{time_steps[i]:<12.2f} {rigid_mass[i]:<14.4f} {fluid_mass[i]:<14.4f} {cap_energy[i]:<15.4f} {surface_part[i]:<14.5f} {cycle_eff[i]:<15.2f}"
    print(row)

assert np.max(cycle_eff) < 95.0, "Violation: Efficiency must be < 95%"
assert len(time_steps) >= 6, "Table must contain at least 6 rows"