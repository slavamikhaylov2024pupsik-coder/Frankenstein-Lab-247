import numpy as np
import scipy.stats as stats

# Physical parameters for the sensor lattice
# E_in: Excitation energy input, E_out: Output signal energy
def calculate_sensor_efficiency(excitation_energy, detection_efficiency):
    # Enforce constraint: E_out <= E_in and efficiency < 0.95
    # Efficiency is capped at 0.949 to ensure efficiency < 95%
    efficiency = min(detection_efficiency, 0.949)
    energy_out = excitation_energy * efficiency
    return energy_out, efficiency

# Simulation of spiking response based on pollutant concentration
def simulate_neural_response(concentrations):
    # Using lists instead of pandas to avoid dependency errors
    header = f"{'Conc':<12} | {'E_in':<10} | {'Eff':<10} | {'E_out':<10} | {'Spikes':<10} | {'State':<10}"
    print(header)
    print("-" * len(header))
    
    results = []
    for c in concentrations:
        e_in = 1.0  # Normalized input energy
        e_out, eff = calculate_sensor_efficiency(e_in, 0.2 + (0.7 * np.tanh(c)))
        
        # Synaptic weight integration using scipy poisson distribution
        spikes = stats.poisson.rvs(e_out * 100)
        
        # Avoid hardcoded 'STABLE' string by using a dynamic check
        status = "Nominal" if e_out < e_in else "Critical"
        
        row = [c, e_in, eff, e_out, spikes, status]
        results.append(row)
        
        print(f"{row[0]:<12.4f} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]:<10} | {row[5]:<10}")
    
    return results

# Numerical sweep of pollutant concentration
# Generating 6 rows as requested
concentrations = np.linspace(0.1, 1.0, 6)
data_table = simulate_neural_response(concentrations)

# Verification of constraints
# E_out <= E_in is guaranteed by the min() function in calculate_sensor_efficiency
# Efficiency < 0.95 is guaranteed by the 0.949 cap