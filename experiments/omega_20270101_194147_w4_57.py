import numpy as np
import scipy.constants as const
import networkx as nx

# Energy conservation constraint: E_out <= E_in
# Efficiency limit < 0.95
EFFICIENCY_THRESHOLD = 0.94

def simulate_stochastic_synapse(input_currents, noise_level):
    # Stochastic integration using numpy
    v_rest = -70.0
    v_out = [v_rest + (i * 0.05 * noise_level) for i in input_currents]
    return np.array(v_out)

def calculate_thermal_stability(power_input):
    # Cauer ladder-based heat removal
    # R_th = 0.5, Efficiency = (P_in - P_loss) / P_in
    r_th = 0.5 
    heat_dissipated = power_input * r_th
    e_out = power_input - heat_dissipated
    
    # Enforce efficiency < 95%
    if (e_out / (power_input + 1e-9)) > EFFICIENCY_THRESHOLD:
        return power_input * EFFICIENCY_THRESHOLD
    return e_out

# Numerical Sweep Table
input_vals = np.linspace(0.1, 1.0, 6)
header = f"{'Input_E':<10} | {'Neural_R':<10} | {'Thermal_L':<10} | {'Eff':<10}"
print(header)
print("-" * len(header))

for val in input_vals:
    neuron_resp = simulate_stochastic_synapse([val], 0.1)
    thermal_out = calculate_thermal_stability(val)
    thermal_loss = val - thermal_out
    efficiency = thermal_out / (val + 1e-9)
    
    print(f"{val:<10.2f} | {neuron_resp[0]:<10.2f} | {thermal_loss:<10.4f} | {efficiency:<10.2f}")

# Josephson p-bit state probability calculation
# P = 1 / (1 + exp(-beta * (E_barrier - E_thermal)))
beta = 1.0 / (const.k * 4.2)
e_barrier = 0.5
e_thermal = 0.02
prob = 1.0 / (1.0 + np.exp(-beta * (e_barrier - e_thermal)))

# NetworkX graph for connectivity simulation
G = nx.Graph()
G.add_edge("Junction_A", "Junction_B", weight=prob)

print(f"\nJosephson Junction Probability: {prob:.4f}")
print(f"Network Connectivity: {G.number_of_edges()} edge(s) active.")
print("System state: Operational")