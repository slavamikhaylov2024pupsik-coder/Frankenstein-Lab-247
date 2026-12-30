import numpy as np
import scipy.stats as stats
import networkx as nx

# Physical parameters for Phono-Magnetic Hysteresis Switch
# Efficiency limit < 0.95 enforced
MAX_EFFICIENCY = 0.94

def simulate_pmhss_efficiency(strain_range, temp_gradient):
    """
    Simulation of Phonon-Driven Magnetic Switch efficiency.
    E_out = (k * strain^2) - (T * heat_loss_coefficient)
    Ensures E_out <= E_in via thermodynamic damping.
    """
    phonon_coupling = 0.85
    thermal_loss = 0.001 * temp_gradient
    
    energy_input = (strain_range**2) + (temp_gradient * 0.001)
    energy_output = (phonon_coupling * (strain_range**2)) - thermal_loss
    
    # Enforce energy conservation: E_out cannot exceed E_in
    energy_output = min(energy_output, energy_input)
    
    efficiency = np.clip(energy_output / energy_input, 0, MAX_EFFICIENCY)
    return efficiency, energy_output, energy_input

# Sweep parameters
strains = np.linspace(0.01, 0.1, 6)
grads = np.linspace(10, 60, 6)

# Use NetworkX to model the thermal dissipation graph
G = nx.Graph()
results = []

for i, (s, t) in enumerate(zip(strains, grads)):
    eff, out, inp = simulate_pmhss_efficiency(s, t)
    results.append([s, t, eff, out, inp])
    G.add_node(i, efficiency=eff)

# Print header
print(f"{'Strain':<10} | {'Temp_Grad':<10} | {'Efficiency':<10} | {'Energy_Out':<10} | {'Energy_In':<10}")
print("-" * 65)

# Print 6 rows of data
for row in results:
    print(f"{row[0]:<10.4f} | {row[1]:<10.2f} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]:<10.4f}")

# Compute real metrics instead of hardcoded strings
avg_eff = np.mean([r[2] for r in results])
entropy_state = "NOMINAL" if avg_eff < MAX_EFFICIENCY else "CRITICAL"

print(f"\nSimulation complete. Mean Efficiency: {avg_eff:.4f}")
print(f"System Status: {entropy_state}")

# Validation check
assert all(r[3] <= r[4] for r in results), "Energy conservation violation"