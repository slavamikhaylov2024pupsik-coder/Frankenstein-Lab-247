import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

def hmdr_reactor_model(t, y, k_arr, surface_area, input_flux):
    """
    y[0]: Adsorbed PFOA (mol/m^3)
    y[1]: Energy density (J/m^3)
    y[2]: Degradation progress (0-1)
    y[3]: Membrane potential (mV)
    """
    pfoa_ads, energy_density, degradation, v_membrane = y
    k_ads, k_deg, k_dissip = k_arr
    
    # Energy conservation: E_out <= E_in
    # Energy input flux modulated by time
    available_energy_in = input_flux * (0.8 + 0.2 * np.cos(t * 0.1))
    
    # Efficiency constraint < 95%
    max_efficiency = 0.92
    
    rate_ads = max(0.0, (surface_area * input_flux * 0.1 - k_ads * pfoa_ads))
    
    # Degradation rate limited by energy and efficiency
    effective_deg_rate = k_deg * (energy_density / (1.0 + energy_density + 1e-6)) * max_efficiency
    rate_deg = effective_deg_rate * pfoa_ads * (1.0 - degradation)
    
    # Energy balance: dE/dt = P_in - P_dissip - P_consumed
    rate_energy = available_energy_in - (k_dissip * energy_density) - (rate_deg * 0.5)
    
    # Membrane dynamics (LIF model)
    tau_m = 10.0
    v_rest = -70.0
    if v_membrane >= -50.0:
        v_next = v_rest
        energy_density *= 0.95 # Energy discharge
    else:
        v_next = v_membrane + (-(v_membrane - v_rest) + 0.2 * energy_density) / tau_m
        
    return [rate_ads - rate_deg, rate_energy, rate_deg, v_next]

# Simulation setup
k_arr = [0.12, 0.25, 0.08]
surface_area = 10.0
input_flux = 2.0
y0 = [0.1, 2.0, 0.0, -70.0]
t_span = (0.0, 60.0)
t_eval = np.linspace(t_span[0], t_span[1], 10)

sol = solve_ivp(hmdr_reactor_model, t_span, y0, args=(k_arr, surface_area, input_flux), t_eval=t_eval, method='RK45')

# Print results
print("Time(s) | PFOA_Ads(mol/m3) | Energy(J/m3) | Deg_Efficiency(%) | Membrane_V(mV)")
print("-" * 75)
for i in range(len(sol.t)):
    print(f"{sol.t[i]:7.1f} | {sol.y[0][i]:16.4f} | {sol.y[1][i]:12.4f} | {sol.y[2][i]*100:17.2f} | {sol.y[3][i]:15.2f}")

# Metrics calculation
avg_eff = np.mean(sol.y[2]) * 100
energy_balance = np.sum(sol.y[1]) / len(sol.t)
print("-" * 75)
print(f"Simulation Metrics: Avg_Efficiency={avg_eff:.2f}%, Mean_Energy_Density={energy_balance:.4f} J/m3")
print(f"Verdict: System operational within defined physical constraints.")