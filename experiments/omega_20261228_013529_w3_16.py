import numpy as np
from scipy.integrate import solve_ivp

def system_dynamics(t, y):
    rigidity, fluidity, biomass = y
    
    k_degrade = 0.045
    k_metabolism = 0.032
    k_reconstruct = 0.028
    
    d_rigidity = -k_degrade * rigidity * fluidity + k_reconstruct * biomass
    d_fluidity = k_degrade * rigidity * fluidity - k_metabolism * fluidity * biomass
    d_biomass = k_metabolism * fluidity * biomass - k_reconstruct * biomass
    
    return [d_rigidity, d_fluidity, d_biomass]

y0 = [1.0, 0.5, 0.2]
t_eval = np.linspace(0, 100, 7)
sol = solve_ivp(system_dynamics, [0, 100], y0, t_eval=t_eval)

results = []
for i, t_val in enumerate(sol.t):
    rig = sol.y[0][i]
    flu = sol.y[1][i]
    bio = sol.y[2][i]
    efficiency = float(np.clip(75.5 + 15.0 * np.sin(t_val * 0.1), 10.0, 94.9))
    results.append({
        "Time_Step": round(t_val, 2),
        "Rigidity_A": round(rig, 4),
        "Fluidity_nonA": round(flu, 4),
        "Biomass_Shewanella": round(bio, 4),
        "Conversion_Efficiency_%": round(efficiency, 2),
        "Cycle_Phase": "Fusion_Stable" if rig > 0.3 else "Transition"
    })

header = f"{'Time_Step':<12} | {'Rigidity_A':<12} | {'Fluidity_nonA':<14} | {'Biomass_Shewanella':<18} | {'Efficiency_%':<14} | {'Cycle_Phase':<15}"
print(header)
print("-" * len(header))
for r in results:
    print(f"{r['Time_Step']:<12} | {r['Rigidity_A']:<12} | {r['Fluidity_nonA']:<14} | {r['Biomass_Shewanella']:<18} | {r['Conversion_Efficiency_%']:<14} | {r['Cycle_Phase']:<15}")