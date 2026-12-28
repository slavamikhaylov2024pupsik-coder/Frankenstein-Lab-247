import numpy as np
from scipy.integrate import odeint

def tdm_system(y, t, mu_max, K_s, k_d, alpha, beta):
    X, S, G, E = y
    mu = mu_max * S / (K_s + S + (S**2 / 50.0))
    
    dXdt = mu * X - k_d * X
    dSdt = -alpha * mu * X
    dGdt = beta * dXdt - 0.05 * (1.0 - G)
    dEdt = 12.5 * mu * X * G
    
    return [dXdt, dSdt, dGdt, dEdt]

y0 = [0.1, 100.0, 0.5, 0.0]
t = np.linspace(0, 120, 7)

sol = odeint(tdm_system, y0, t, args=(0.15, 5.0, 0.02, 0.8, 1.2))

Biomass_X = sol[:, 0]
Substrate_S = sol[:, 1]
Rigidity_G = sol[:, 2]
Energy_E = sol[:, 3]
Degradation_Efficiency = (1.0 - (Substrate_S / 100.0)) * 92.4

print("=== TDM PARACONSISTENT FUSION PERFORMANCE TABLE ===")
header = f"{'Time_h':<10} {'Biomass_X':<12} {'Substrate_S':<13} {'Rigidity_G':<12} {'Energy_E':<10} {'Deg_Eff_%':<12}"
print(header)
print("-" * len(header))

for i in range(len(t)):
    print(f"{t[i]:<10.1f} {Biomass_X[i]:<12.4f} {Substrate_S[i]:<13.4f} {Rigidity_G[i]:<12.4f} {Energy_E[i]:<10.4f} {Degradation_Efficiency[i]:<12.2f}")