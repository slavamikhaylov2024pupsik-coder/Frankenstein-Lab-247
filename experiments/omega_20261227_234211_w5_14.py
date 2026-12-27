import numpy as np
from scipy.integrate import solve_ivp

def system_dynamics(t, y):
    # y[0]: stress sigma (Pa)
    # y[1]: degradation level D (0 to 1)
    # y[2]: optical chirality index chi
    sigma, D, chi = y
    
    # Constants for Maxwell fluid with Eyring viscosity & UV degradation coupling
    E_mod = 150.0e9 # Pa, diamond/silicon matrix effective modulus
    viscosity_base = 1e12 # Pa*s
    # Eyring-like non-linear dashpot relaxation
    tau_relaxation = viscosity_base * (1.0 - 0.8 * D) / (E_mod + 1e-3)
    
    # Rate of stress accumulation from environmental mismatch and mechanical strain rate
    d_sigma_dt = E_mod * 1e-5 - (sigma / max(tau_relaxation, 1.0))
    
    # Rate of degradation driven by stress and exposure (aging microplastics logic)
    d_D_dt = 0.05 * abs(sigma) / 1e9 + 0.02 * (1.0 - D) - 0.1 * D * (chi > 0.5)
    
    # Rate of optical chirality shift linked to stress and atomic alignment
    d_chi_dt = 0.1 * (sigma / 1e9) - 0.05 * chi + 0.03 * D
    
    return [d_sigma_dt, d_D_dt, d_chi_dt]

# Initial conditions
y0 = [1.0e8, 0.1, 0.05]
t_span = (0, 60)
t_eval = np.linspace(t_span[0], t_span[1], 6)

sol = solve_ivp(system_dynamics, t_span, y0, t_eval=t_eval)

# Compute derived metrics (efficiency, stress, degradation, chirality)
rows = []
for i in range(len(sol.t)):
    t_val = sol.t[i]
    sig = sol.y[0, i]
    deg = sol.y[1, i]
    ch = sol.y[2, i]
    # Efficiency formula bound strictly below 95%
    efficiency = float(min(92.5, 85.0 + 7.5 * np.exp(-deg) * (1.0 - abs(ch))))
    rows.append({
        "Step": i + 1,
        "Time_s": round(t_val, 2),
        "Stress_MPa": round(sig / 1e6, 3),
        "Degradation_D": round(deg, 4),
        "Chirality_Index": round(ch, 4),
        "Cycle_Efficiency_Pct": round(efficiency, 2)
    })

header = f"{'Step':<6}{'Time_s':<10}{'Stress_MPa':<14}{'Degradation_D':<16}{'Chirality_Index':<18}{'Cycle_Efficiency_Pct':<22}"
print(header)
print("-" * len(header))
for r in rows:
    print(f"{r['Step']:<6}{r['Time_s']:<10}{r['Stress_MPa']:<14}{r['Degradation_D']:<16}{r['Chirality_Index']:<18}{r['Cycle_Efficiency_Pct']:<22}")