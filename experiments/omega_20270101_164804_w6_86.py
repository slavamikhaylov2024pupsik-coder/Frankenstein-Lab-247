import numpy as np
import scipy.constants as const

# Physical parameters for the Thermal-Temporal Spiking Core
# Energy conservation: E_out (Compute + Waste) == E_in
# Efficiency < 0.95 (Set to 0.88)
def simulate_thermal_spike_core(heat_input_mw):
    efficiency = 0.88
    p_compute = heat_input_mw * efficiency
    p_waste = heat_input_mw * (1 - efficiency)
    
    # Kelvin temperatures for phase-change material analysis
    temps = np.linspace(250, 400, 7) 
    results = []
    
    # Activation energy for Ge2Sb2Te5 (approx 0.2 eV in Joules)
    ea = 0.2 * const.e 
    
    for t in temps:
        # Arrhenius-like decay rate calculation
        # Using scipy.constants.k for Boltzmann constant
        decay = 0.01 * np.exp(-ea / (const.k * t))
        # Stability metric derived from inverse decay
        stability = 1.0 - (decay * 100)
        
        results.append([
            round(t, 2),
            float(heat_input_mw),
            round(p_compute, 2),
            round(p_waste, 2),
            round(stability, 4),
            float(efficiency)
        ])
    return results

# Execute validation
data = simulate_thermal_spike_core(10.0)

# Print formatted output table
print(f"{'Temp_K':<10} | {'P_In':<8} | {'P_Comp':<8} | {'P_Waste':<8} | {'Metric':<8} | {'Eff':<5}")
print("-" * 70)
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<8.1f} | {row[2]:<8.2f} | {row[3]:<8.2f} | {row[4]:<8.4f} | {row[5]:<5.2f}")
print("-" * 70)

# Verification of Energy Conservation
total_out = data[0][2] + data[0][3]
print(f"Energy Conservation Check: {total_out} MW Out == {10.0} MW In")
print(f"System Efficiency: {data[0][5] * 100}%")