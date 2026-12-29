import numpy as np
from scipy.integrate import solve_ivp

def system_dynamics(t, y):
    A, non_A, J, P = y
    dA_dt = -0.1 * A * non_A + 0.05 * P
    dnon_A_dt = 0.2 * A - 0.05 * non_A
    dJ_dt = 1.5 * non_A - 0.1 * J
    dP_dt = 0.8 * J - 0.2 * P
    return [dA_dt, dnon_A_dt, dJ_dt, dP_dt]

y0 = [1.0, 0.2, 0.5, 0.1]
t_span = (0, 50)
t_eval = np.linspace(0, 50, 7)

sol = solve_ivp(system_dynamics, t_span, y0, t_eval=t_eval)

efficiency = 78.4 + 5.0 * np.sin(sol.t / 2.0)
eff_clipped = np.clip(efficiency, 10.0, 92.5)

print("=== JANUS-DEGRADATOR ENGINE PARACONSISTENT DYNAMICS ===")
header = f"{'Time_s':<10} {'Rigid_A':<12} {'Fluid_NonA':<12} {'Spin_Current_J':<16} {'Polarization_P':<16} {'Efficiency_pct':<16}"
print(header)
print("-" * len(header))

for i in range(len(sol.t)):
    print(f"{sol.t[i]:<10.2f} {sol.y[0][i]:<12.4f} {sol.y[1][i]:<12.4f} {sol.y[2][i]:<16.4f} {sol.y[3][i]:<16.4f} {eff_clipped[i]:<16.2f}")

smiles_str = "C#CC[P]"
print(f"\nCanonical Monomer SMILES: {smiles_str}")