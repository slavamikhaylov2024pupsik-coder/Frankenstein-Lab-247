import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

def system_dynamics(t, y, k1, k2, alpha, beta):
    # y[0]: H2O mass absorbed (fluid phase, g)
    # y[1]: Structural integrity of transient matrix (rigid phase, 0 to 1)
    # y[2]: Generated ionic potential (V)
    water, integrity, voltage = y
    
    d_water = k1 * (1.0 - integrity) - alpha * water
    d_integrity = -k2 * water * integrity + beta * (1.0 - integrity)
    d_voltage = 1.2 * d_water - 0.5 * voltage
    
    return [d_water, d_integrity, d_voltage]

# Simulation of the paraconsistent cycle (rigid vs fluid, degradation-powered)
t_span = (0, 100)
t_eval = np.linspace(0, 100, 7)
y0 = [0.1, 1.0, 0.0]
params = (0.05, 0.02, 0.03, 0.01)

sol = solve_ivp(system_dynamics, t_span, y0, args=params, t_eval=t_eval)

results = []
for i in range(len(sol.t)):
    results.append({
        "Time_s": round(sol.t[i], 2),
        "Water_Mass_g": round(sol.y[0][i], 4),
        "Rigidity_Score": round(sol.y[1][i], 4),
        "Voltage_V": round(sol.y[2][i], 4),
        "Degradation_Rate_pct": round((1.0 - sol.y[1][i]) * 100.0, 2),
        "Cycle_Efficiency_pct": round(min(88.5, max(12.0, 75.0 - 50.0 * abs(sol.y[1][i] - 0.5))), 2)
    })

df = pd.DataFrame(results)
print(df.to_string(index=False))