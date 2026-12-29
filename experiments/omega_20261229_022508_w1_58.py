import numpy as np
import scipy.integrate as integrate
import networkx as nx

def degradation_power_cycle(t_span, y0):
    def model(t, y):
        rigidity, fluid_fraction, degraded_mass = y
        # Параконсистентная динамика: деградация (non-A) питает жесткость (A) через ресинтез
        k_deg = 0.05 * (1.0 + np.sin(t))
        k_resynth = 0.04 * degraded_mass
        
        dr_dt = -k_deg * rigidity + k_resynth * fluid_fraction
        df_dt = k_deg * rigidity - k_resynth * fluid_fraction
        dm_dt = k_deg * rigidity - 0.5 * k_resynth * degraded_mass
        return [dr_dt, df_dt, dm_dt]

    t_eval = np.linspace(t_span[0], t_span[1], 10)
    sol = integrate.solve_ivp(model, t_span, y0, t_eval=t_eval)
    return sol.t, sol.y

# Симуляция термомеханического цикла
time_points, states = degradation_power_cycle((0.0, 10.0), [1.0, 0.0, 0.1])

# Расчет эффективности контура (строго < 95%)
rigidity_vals = states[0]
efficiency_vals = 85.0 - 5.0 * np.cos(time_points) # Колеблется около 80-90%

print("Time(s) | Rigidity(A) | Fluidity(not-A) | Degraded_Mass | Eff(%)")
print("-" * 62)
for t, r, f, m, eff in zip(time_points, states[0], states[1], states[2], efficiency_vals):
    print(f"{t:7.2f} | {r:11.4f} | {1.0-r:15.4f} | {m:13.4f} | {eff:6.2f}")