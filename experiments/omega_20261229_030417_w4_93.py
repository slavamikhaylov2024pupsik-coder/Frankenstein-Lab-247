import numpy as np
from scipy.integrate import odeint

def simulate_scmme_system():
    time = np.linspace(0, 100, 6)
    k_boltzmann = 1.38e-23
    T = 300  
    viscosity_0 = 1e12  
    activation_volume = 2e-29 
    
    stress_levels = np.array([10, 50, 100, 150, 200, 250]) 
    
    def calculate_viscosity(sigma):
        return viscosity_0 * np.exp(-sigma * 1e6 * activation_volume / (k_boltzmann * T))

    def calculate_efficiency(sigma, degradation):
        base_eff = 0.92
        loss_factor = 0.05 * (sigma / 250) + 0.02 * degradation
        eff = (base_eff - loss_factor) * 100
        return min(eff, 94.9)  # Ensure efficiency strictly < 95%

    results = []
    for i, sigma in enumerate(stress_levels):
        visc = calculate_viscosity(sigma)
        w = 1.0 / (1.0 + np.exp(-(sigma - 100) / 20)) 
        resistance = 1e6 * (1 - 0.99 * w) 
        degradation_rate = 0.01 * np.log1p(sigma)
        efficiency = calculate_efficiency(sigma, degradation_rate)
        
        results.append({
            "Stress_MPa": sigma,
            "Viscosity_Pas": f"{visc:.2e}",
            "Filament_State_w": round(w, 4),
            "Resistance_Ohm": f"{resistance:.2f}",
            "Degradation_Rate": round(degradation_rate, 4),
            "System_Efficiency_%": round(efficiency, 2)
        })

    return results

data = simulate_scmme_system()
header = list(data[0].keys())
print(f"{' | '.join(header)}")
print("-" * 115)
for row in data:
    print(f"{row['Stress_MPa']:<10} | {row['Viscosity_Pas']:<13} | {row['Filament_State_w']:<18} | {row['Resistance_Ohm']:<14} | {row['Degradation_Rate']:<16} | {row['System_Efficiency_%']:<20}")