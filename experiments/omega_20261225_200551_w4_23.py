import numpy as np

def simulate_nres_performance(area_sq_m, input_power_density, defect_rate):
    """
    Simulation of energy harvesting and self-healing recovery efficiency.
    SiC MOSCAP efficiency is typically limited by interface trapping (D1).
    Self-healing efficiency decreases with high defect density (D3).
    """
    # SiC MOSCAP Energy Harvesting Efficiency (0.2 - 0.4 range)
    sic_harvesting_eff = 0.35 
    
    # Memristive interface states impact on logic retention (D1)
    interface_state_loss = 0.05
    
    # Self-healing efficiency based on polymer chain sliding (D3)
    healing_efficiency = max(0, 0.98 - (defect_rate * 0.15))
    
    # Total system power output after degradation and healing
    raw_power = area_sq_m * input_power_density * sic_harvesting_eff
    recoverable_power = raw_power * healing_efficiency * (1 - interface_state_loss)
    
    return {
        "Area (m2)": area_sq_m,
        "Harvested Power (W)": round(raw_power, 4),
        "Recovered Power (W)": round(recoverable_power, 4),
        "System Integrity (%)": round(healing_efficiency * 100, 2)
    }

# Parameters: 0.1m^2 surface, 1000W/m^2 solar/thermal flux, 2.0 defect index
results = simulate_nres_performance(0.1, 1000, 2.0)
for key, value in results.items():
    print(f"{key}: {value}")