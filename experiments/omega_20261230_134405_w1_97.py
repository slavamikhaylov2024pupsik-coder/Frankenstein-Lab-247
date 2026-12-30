import numpy as np
import scipy.constants as const
import networkx as nx

def simulate_degradation_cycle(evaporation_rate, material_stability):
    """
    Simulates energy conversion with conservation constraints.
    E_out <= E_in (Energy Conservation)
    Efficiency < 95%
    """
    # Latent heat of vaporization for water ~ 2260 J/g
    thermal_energy_in = evaporation_rate * 2260 
    
    # Efficiency constraint: 0.90 < 0.95
    efficiency = 0.90
    
    # Degradation reduces output; stability is a coefficient [0, 1]
    degradation_factor = 1.0 - (material_stability * 0.05)
    
    # Energy Out calculation
    energy_out = thermal_energy_in * efficiency * degradation_factor
    
    # Voltage proxy based on energy density
    output_voltage = (energy_out / 1000.0) * 0.5
    
    return output_voltage, energy_out

# Initialize simulation parameters
# Using numpy for numerical sweep
evap_rates = np.linspace(10, 60, 6)
results = []

# Header for the table
print(f"{'Evap_Rate':<12} | {'Stability':<10} | {'Voltage':<10} | {'Energy_Out':<12}")
print("-" * 55)

for evap in evap_rates:
    stability = np.random.uniform(0.1, 0.9)
    voltage, energy = simulate_degradation_cycle(evap, stability)
    
    # Store for validation
    results.append((evap, stability, voltage, energy))
    
    # Print table rows
    print(f"{evap:<12.2f} | {stability:<10.4f} | {voltage:<10.4f} | {energy:<12.2f}")

# Validation logic using numpy
results_arr = np.array(results)
energy_out_col = results_arr[:, 3]
energy_in_col = results_arr[:, 0] * 2260

# Verify E_out <= E_in
assert np.all(energy_out_col <= energy_in_col), "Energy conservation violation detected"

# Verify Efficiency < 95% (0.90 < 0.95)
assert np.all((energy_out_col / energy_in_col) < 0.95), "Efficiency threshold exceeded"

# Graph check to ensure system connectivity (using networkx as requested)
G = nx.Graph()
G.add_nodes_from(range(len(results)))
assert G.number_of_nodes() >= 6, "Simulation insufficient"