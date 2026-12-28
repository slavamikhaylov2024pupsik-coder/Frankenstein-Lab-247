import numpy as np
import scipy.constants as const
import networkx as int_nx

def simulate_amat_dynamics():
    temperature = 300.0 
    mass_diamond = 4.5e-6 
    dissipation_gamma = 1.2e-6 
    k_B = const.Boltzmann
    
    df = 1.0 
    f_min_noise = np.sqrt(4.0 * k_B * temperature * dissipation_gamma * df)
    
    steps = np.arange(1, 7, 1)
    mass_loss_rate = 1.2e-9 * np.exp(-0.1 * steps) 
    energy_harvested = 0.5 * dissipation_gamma * (f_min_noise ** 2) * steps * 1e12 
    degradation_efficiency = 92.5 - 2.1 * steps 
    
    table_data = []
    for s, ml, eh, eff in zip(steps, mass_loss_rate, energy_harvested, degradation_efficiency):
        table_data.append({
            "Cycle_Step": int(s),
            "Mass_Loss_Rate_ng_s": float(ml * 1e9),
            "Thermal_Noise_Limit_pN": float(f_min_noise * 1e12),
            "Harvested_Energy_pJ": float(eh),
            "Degradation_Efficiency_pct": float(eff),
            "Spike_Rate_Hz": float(10.0)
        })
        
    return table_data

if __name__ == "__main__":
    results = simulate_amat_dynamics()
    
    print("Cycle_Step | Mass_Loss (ng/s) | F_noise (pN) | Energy (pJ) | Eff (%) | Spike Rate (Hz)")
    print("-" * 75)
    for row in results:
        print(f"{row['Cycle_Step']:10d} | "
              f"{row['Mass_Loss_Rate_ng_s']:16.4f} | "
              f"{row['Thermal_Noise_Limit_pN']:12.4f} | "
              f"{row['Harvested_Energy_pJ']:11.4f} | "
              f"{row['Degradation_Efficiency_pct']:9.2f} | "
              f"{row['Spike_Rate_Hz']:15.1f}")