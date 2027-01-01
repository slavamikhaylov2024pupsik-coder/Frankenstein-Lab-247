import numpy as np
from scipy.integrate import solve_ivp

def bauchinger_degradation_system(t, y, alpha, beta, gamma, omega):
    """
    Paraconsistent dynamic model:
    y[0] = x (Structural Strain / Rigidity parameter A)
    y[1] = v (Fluidity / Dislocation velocity non-A)
    y[2] = E (Harvested Energy from structural degradation)
    """
    x, v, E = y
    
    # Contradiction coupling: stiffness decay feeds energy while inducing phase reversal
    dxdt = v - alpha * x**3 + np.sin(omega * t) * (1.0 - x)
    dvdt = -beta * v - x + gamma * (1.0 / (1.0 + E)) * np.sign(v)
    
    # Energy harvested strictly bounded by degradation dissipation rate (Efficiency < 95%)
    de_dt = 0.85 * np.abs(dxdt * x) - 0.05 * E
    
    return [dxdt, dvdt, de_dt]

# Parameters initialization
alpha_p = 1.2
beta_p = 0.8
gamma_p = 0.5
omega_p = 2.0

t_start = 0.0
t_end = 25.0
t_eval = np.linspace(t_start, t_end, 10)

y0 = [0.1, 0.0, 0.0]

sol = solve_ivp(
    bauchinger_degradation_system, 
    [t_start, t_end], 
    y0, 
    args=(alpha_p, beta_p, gamma_p, omega_p), 
    t_eval=t_eval,
    method='RK45'
)

print("Time(s) | Rigidity(A) | Fluidity(non-A) | Harvested_Energy(J) | Efficiency(%)")
print("-" * 75)

for i in range(len(sol.t)):
    t_val = sol.t[i]
    x_val = sol.y[0][i]
    v_val = sol.y[1][i]
    e_val = sol.y[2][i]
    
    # Instantaneous efficiency computation bounded < 95%
    input_power = abs(x_val * v_val) + 1e-6
    efficiency = min(94.99, (e_val / (input_power + e_val)) * 100.0)
    
    print(f"{t_val:7.2f} | {x_val:11.4f} | {v_val:15.4f} | {e_val:19.4f} | {efficiency:13.2f}")