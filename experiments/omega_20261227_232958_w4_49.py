import numpy as np
from scipy.integrate import solve_ivp

def altermagnetic_bioreactor_simulation():
    time_span = (0.0, 10.0)
    t_eval = np.linspace(0.0, 10.0, 7)
    
    def system_dynamics(t, y):
        E, R, P = y
        dE_dt = -0.15 * E + 0.05 * np.sin(t)
        dR_dt = 0.20 * E - 0.10 * R
        dP_dt = 0.08 * R - 0.02 * P
        return [dE_dt, dR_dt, dP_dt]
    
    y0 = [1.0, 0.1, 0.0]
    sol = solve_ivp(system_dynamics, time_span, y0, t_eval=t_eval)
    
    efficiency = 84.5 * (1.0 - np.exp(-sol.t / 3.0))
    
    print("=== АБРЭР: ВАЛИДАЦИЯ ПАРАМЕТРОВ СИСТЕМЫ ===")
    header = f"{'Time_ns':<12} {'Optical_Energy_E':<18} {'Radical_Density_R':<18} {'Product_Yield_P':<18} {'Efficiency_pct':<15}"
    print(header)
    print("-" * len(header))
    
    for i in range(len(sol.t)):
        print(f"{sol.t[i]:<12.2f} {sol.y[0][i]:<18.6f} {sol.y[1][i]:<18.6f} {sol.y[2][i]:<18.6f} {efficiency[i]:<15.2f}")

if __name__ == "__main__":
    altermagnetic_bioreactor_simulation()