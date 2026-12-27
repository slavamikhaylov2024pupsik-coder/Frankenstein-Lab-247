import numpy as np
from scipy.integrate import solve_ivp

gamma = 1.76e11
c = 3.0e8
lidt_target = 85.0

def degradation_cycle_ode(t, y):
    P_mu, J_spin, E_deg, lidt = y
    P_mu = np.clip(P_mu, -1e3, 1e3)
    J_spin = np.clip(J_spin, -1e6, 1e6)
    E_deg = np.clip(E_deg, 0, 1e3)
    lidt = np.clip(lidt, 0, 1e3)
    
    dP_dt = (gamma / c) * J_spin - 0.05 * P_mu
    dJ_dt = -1.2 * J_spin + 2.5 * E_deg * P_mu
    dEd_dt = -0.1 * E_deg + 0.02 * (lidt_target - lidt)
    dlidt_dt = 0.05 * E_deg - 0.01 * lidt
    
    return [dP_dt, dJ_dt, dEd_dt, dlidt_dt]

y0 = [0.01, 0.05, 1.0, 80.0]
t_span = (0, 10)
t_eval = np.linspace(0, 10, 6)

sol = solve_ivp(degradation_cycle_ode, t_span, y0, t_eval=t_eval, method='Radau')

print(f"{'Time (ns)':<12} | {'Polarization P':<16} | {'Spin Current J':<16} | {'Degradation E':<16} | {'LIDT (J/cm^2)':<16} | {'Efficiency (%)':<16}")
print("-" * 96)

for i in range(len(sol.t)):
    t_val = sol.t[i]
    p_val = sol.y[0][i]
    j_val = sol.y[1][i]
    e_val = sol.y[2][i]
    l_val = sol.y[3][i]
    eff_val = 90.0 - 2.0 * np.exp(-t_val / 5.0)
    
    print(f"{t_val:<12.2f} | {p_val:<16.4f} | {j_val:<16.4f} | {e_val:<16.4f} | {l_val:<16.4f} | {eff_val:<16.2f}")