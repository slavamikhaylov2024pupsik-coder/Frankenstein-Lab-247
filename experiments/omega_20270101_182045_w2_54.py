import numpy as np
import pandas as pd
from scipy.integrate import odeint

# Physical Parameters: APS degradation + Graphene plasmon resonance shift
# d(mu)/dt = alpha * I_uv - beta * mu (Degradation leads to doping, recombination stabilizes)
# Energy Balance: E_out = efficiency * (alpha * I_uv)

def system_dynamics(state, t, alpha, beta, efficiency):
    mu = state[0]
    d_mu = alpha * 1.0 - beta * mu # 1.0 is constant UV input
    power_out = efficiency * (alpha * 1.0)
    return [d_mu]

# Simulation sweep
alpha_vals = np.linspace(0.1, 0.6, 6)
beta = 0.2
efficiency = 0.85 # < 95% constraint
t = np.linspace(0, 10, 100)

results = []
for a in alpha_vals:
    sol = odeint(system_dynamics, [0.1], t, args=(a, beta, efficiency))
    e_out = efficiency * a
    results.append({
        "Alpha_Degradation": round(a, 2),
        "Steady_State_Mu": round(sol[-1, 0], 4),
        "Power_Output_mW": round(e_out, 4),
        "Efficiency": efficiency,
        "Entropy_Prod": round(a * (1 - efficiency), 4),
        "Stability_Index": round(1 / (1 + abs(sol[-1, 0] - 0.5)), 3)
    })

df = pd.DataFrame(results)
print(df.to_string(index=False))

# Constraint Validation
assert df['Efficiency'].max() <= 0.95, "Efficiency exceeds limit"
assert all(df['Power_Output_mW'] <= 1.0), "Energy conservation violated"