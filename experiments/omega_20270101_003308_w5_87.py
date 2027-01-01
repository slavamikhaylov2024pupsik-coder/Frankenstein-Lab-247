import numpy as np
import pandas as pd
from scipy.integrate import odeint

# Constants for the Paraconsistent cycle
# degradation_rate (gamma) drives spiking_potential (V)
# V_threshold is the stability limit
def system_dynamics(state, t, alpha, beta, gamma_base):
    mu, v_spike = state
    dmu_dt = -alpha * (gamma_base + 0.1 * v_spike)
    dv_dt = beta * (mu) - 0.05 * v_spike # energy dissipation
    return [dmu_dt, dv_dt]

def simulate_cycle():
    t = np.linspace(0, 10, 6)
    alpha, beta, gamma_base = 0.5, 0.2, 0.1
    initial_state = [1.0, 0.0]
    
    results = []
    for time_step in t:
        sol = odeint(system_dynamics, initial_state, [0, time_step], args=(alpha, beta, gamma_base))
        mu, v = sol[-1]
        energy_out = 0.9 * v * beta 
        efficiency = min(0.94, (energy_out / (1.0 - mu + 1e-9)) if (1-mu) > 0 else 0)
        results.append([time_step, mu, v, energy_out, efficiency, "STABLE" if v < 2.0 else "DEGRADED"])
    
    df = pd.DataFrame(results, columns=["Time", "Chemical_Potential", "Spike_Potential", "Energy_Out", "Efficiency", "Status"])
    print(df.to_string(index=False))

if __name__ == "__main__":
    simulate_cycle()