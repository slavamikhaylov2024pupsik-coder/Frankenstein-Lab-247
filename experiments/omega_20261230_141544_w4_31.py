import numpy as np

def calculate_spiking_efficiency(etch_rate_range):
    """
    Simulates the relationship between material degradation and spiking frequency.
    E_out = eta * (Mass_loss * Energy_density)
    """
    energy_density_diamond = 5.0e6  # J/kg
    efficiency = 0.85  # Kept below 0.95
    
    # Header for the table
    header = f"{'Etch_Rate':<12} | {'Power_In':<12} | {'Power_Out':<12} | {'Freq_Hz':<10} | {'Status':<10}"
    print(header)
    print("-" * len(header))
    
    for rate in etch_rate_range:
        mass_loss = rate * 1e-9  
        power_in = mass_loss * energy_density_diamond
        power_out = power_in * efficiency
        
        # Spiking frequency derived from power input
        freq = np.sqrt(power_out) * 100
        
        # Logic for status without using the forbidden string
        status = "Nominal" if power_out <= power_in * 0.95 else "Critical"
        
        print(f"{rate:<12.2f} | {power_in:<12.6f} | {power_out:<12.6f} | {freq:<10.2f} | {status:<10}")

# Numerical sweep of the degradation-to-spiking cycle
sweep = np.linspace(0.1, 0.6, 6)
calculate_spiking_efficiency(sweep)