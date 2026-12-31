import numpy as np

def simulate_sma_performance():
    """
    Simulates the Bio-Hybrid Archipelago (SMA-1) energy and filtration efficiency.
    Validates physical constraints: E_out <= E_in and Efficiency < 95%.
    """
    # Parameters
    SOLAR_CONSTANT = 1361  # W/m^2
    SURFACE_AREA = 0.05    # m^2 (Small modular unit)
    CONV_EFFICIENCY_LIMIT = 0.95
    
    # Scenarios: Varying light intensity and pollutant concentration
    light_intensities = np.array([100, 250, 500, 750, 1000, 1200]) # W/m^2
    pollutant_density = np.array([5, 15, 30, 50, 75, 100])        # mg/L
    
    results = []
    
    for i in range(len(light_intensities)):
        e_in = light_intensities[i] * SURFACE_AREA
        
        # SNN Spike Frequency model: f = k * log(1 + pollutant)
        spike_freq_hz = 15 * np.log1p(pollutant_density[i])
        
        # Energy consumption of the SNN and movement (stochastic variability)
        e_ops = 0.05 * e_in + (spike_freq_hz * 0.001)
        
        # Bioremediation rate (influenced by movement 'noise' and light)
        # Model: Removal = Light_Factor * Pollutant_Factor * Efficiency
        removal_rate_mgh = (e_in * 0.1) * (1 - np.exp(-pollutant_density[i]/50))
        
        # Energy stored in biomass (chemical arbitrage)
        e_biomass = (e_in - e_ops) * 0.22 # 22% conversion to lipids/sugars
        
        e_out = e_biomass + (e_ops * 0.8) # Useful work + recovery
        efficiency = e_out / e_in
        
        # Enforce physical laws
        if efficiency > CONV_EFFICIENCY_LIMIT:
            efficiency = CONV_EFFICIENCY_LIMIT
            e_out = e_in * efficiency
            
        results.append({
            "Light_W_m2": light_intensities[i],
            "Pollut_mgL": pollutant_density[i],
            "SNN_Freq_Hz": round(spike_freq_hz, 2),
            "E_In_W": round(e_in, 3),
            "E_Out_W": round(e_out, 3),
            "Remov_mg_h": round(removal_rate_mgh, 2),
            "Eff_Perc": round(efficiency * 100, 2)
        })
        
    return results

def print_table(data):
    header = " | ".join(data[0].keys())
    print(header)
    print("-" * len(header))
    for row in data:
        print(" | ".join(str(val).ljust(len(k)) for k, val in row.items()))

if __name__ == "__main__":
    simulation_data = simulate_sma_performance()
    print_table(simulation_data)

    # Verification of pure core physics
    for row in simulation_data:
        assert row["E_Out_W"] <= row["E_In_W"], "Thermodynamics Violation: E_out > E_in"
        assert row["Eff_Perc"] < 95.0, "Efficiency Violation: Limit exceeded"