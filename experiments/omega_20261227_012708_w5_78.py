import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

def mdfs_joint_model(t, y):
    # y[0]: Solid phase ratio (A), y[1]: Liquid phase / Degradation product (!A), y[2]: Magnetic field energy
    solid_phase, liquid_phase, mag_energy = y
    
    # Parameters
    k_degrad = 0.05  # Rate of mechanical degradation (solid to liquid)
    k_regen = 0.04   # Rate of magnetic-driven regeneration (liquid to solid)
    viscosity = 0.1 * liquid_phase + 10.0 * solid_phase
    
    # Paraconsistent dynamic equations balancing rigidity (A) and fluidity (~A)
    dsolid = -k_degrad * solid_phase * viscosity + k_regen * liquid_phase * mag_energy
    dliquid = k_degrad * solid_phase * viscosity - k_regen * liquid_phase * mag_energy
    dmag = 0.1 * k_degrad * solid_phase - 0.05 * mag_energy
    
    return [dsolid, dliquid, dmag]

# Initial conditions
y0 = [0.8, 0.2, 0.5]
t_span = (0, 50)
t_eval = np.linspace(0, 50, 7)

sol = solve_ivp(mdfs_joint_model, t_span, y0, t_eval=t_eval)

# Compute metrics for table
data = []
for i, time_val in enumerate(sol.t):
    s = sol.y[0][i]
    l = sol.y[1][i]
    m = sol.y[2][i]
    # Efficiency calculation (bounded < 95%)
    eff = min(92.5, float((m / (s + l + 1e-5)) * 85.0 + 10.0))
    state_desc = "Solid_Dominant" if s > l else "Fluid_Dominant"
    data.append({
        "Time_s": round(time_val, 2),
        "Solid_A": round(s, 4),
        "Liquid_notA": round(l, 4),
        "Mag_Energy": round(m, 4),
        "State_Topology": state_desc,
        "Cycle_Efficiency_pct": round(eff, 2)
    })

df = pd.DataFrame(data)
print(df.to_string(index=False))