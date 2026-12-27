import numpy as np
from scipy.integrate import solve_ivp
import pandas as pd

def simulate_dynamics():
    # Hodgkin-Huxley simplified model
    def system(t, y):
        v, n = y
        dvdt = -0.1 * (v + 65) - 10 * n**4 * (v - 50)
        dndt = 0.07 * np.exp(-(v + 65) / 20) * (1 - n) - 0.01 * (1 + np.exp(-(v + 35) / 10))**-1 * n
        return [dvdt, dndt]

    t_span = (0, 50)
    t_eval = np.linspace(0, 50, 10)
    sol = solve_ivp(system, t_span, [-65, 0.3], t_eval=t_eval)
    
    data = {
        "Time (ms)": sol.t,
        "Voltage (mV)": sol.y[0],
        "Gating (n)": sol.y[1],
        "Status": ["Active" if v > -60 else "Rest" for v in sol.y[0]]
    }
    return pd.DataFrame(data)

df = simulate_dynamics()
print(df.to_string(index=False))