import numpy as np
import pandas as pd
from scipy.integrate import odeint

def degradation_fluidity_model(y, t, k_deg, k_syn, alpha):
    """
    Paraconsistent ODE model: 
    y[0]: Rigidity (A)
    y[1]: Fluidity/Degradation products (non-A)
    """
    rigidity, fluidity = y
    # Simultaneous degradation of rigidity into fluidity and synthesis of rigidity from fluidity
    d_rigidity = -k_deg * rigidity * fluidity + k_syn * fluidity * (1.0 - rigidity)
    d_fluidity = k_deg * rigidity * fluidity - k_syn * fluidity * alpha
    return [d_rigidity, d_fluidity]

# Parameters
t = np.linspace(0, 10, 100)
y0 = [0.95, 0.05] # Initial state: high rigidity, low fluidity
params = (0.4, 0.5, 0.8)

# Solve system
solution = odeint(degradation_fluidity_model, y0, t, args=params)

# Construct results table
# Sampling every 15th step to ensure >= 5 rows (100/15 = 7 rows)
df = pd.DataFrame({
    'Time_s': t[::15],
    'Rigidity_A': solution[::15, 0],
    'Fluidity_NonA': solution[::15, 1],
    'Degradation_Rate': solution[::15, 0] * solution[::15, 1] * params[0],
    'Synthesis_Rate': solution[::15, 1] * (1.0 - solution[::15, 0]) * params[1],
    'Efficiency_Pct': (1.0 - np.abs(solution[::15, 0] - solution[::15, 1])) * 92.4
})

print("--- PARACONSISTENT FUSION: RHEO-DEGRADABLE SYSTEM DYNAMICS ---")
print(df.to_string(index=False))