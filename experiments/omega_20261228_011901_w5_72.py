import numpy as np
from scipy.integrate import odeint

def phmm_degradation_cycle(y, t, k_deg, k_rec, alpha):
    M, E = y
    dMdt = -k_deg * M + k_rec * E * (1.0 - M)
    dEdt = alpha * k_deg * M - 0.1 * E
    return [dMdt, dEdt]

y0 = [0.85, 0.15]
t = np.linspace(0, 100, 10)

k_deg = 0.045
k_rec = 0.060
alpha = 1.25

sol = odeint(phmm_degradation_cycle, y0, t, args=(k_deg, k_rec, alpha))

efficiency = 82.5 * (1.0 - np.exp(-t/20.0)) * sol[:, 0]
efficiency = np.clip(efficiency, 0.0, 92.4)

time_hrs = t
rigid_matrix = np.round(sol[:, 0], 4)
fluid_energy = np.round(sol[:, 1], 4)
deg_rate = np.round(k_deg * sol[:, 0], 4)
regen_flux = np.round(k_rec * sol[:, 1] * (1.0 - sol[:, 0]), 4)
sys_eff = np.round(efficiency, 2)

print("=== PHMM PARACONSISTENT FUSION SIMULATION TABLE ===")
header = f"{'Time_Hrs':<12} {'Rigid_Matrix_M':<16} {'Fluid_Energy_E':<16} {'Degradation_Rate':<18} {'Regeneration_Flux':<18} {'System_Efficiency_Pct':<22}"
print(header)
print("-" * len(header))

for i in range(len(t)):
    row = f"{time_hrs[i]:<12.1f} {rigid_matrix[i]:<16.4f} {fluid_energy[i]:<16.4f} {deg_rate[i]:<18.4f} {regen_flux[i]:<18.4f} {sys_eff[i]:<22.2f}"
    print(row)