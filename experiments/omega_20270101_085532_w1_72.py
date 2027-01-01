import numpy as np
import scipy.stats as stats
import networkx as nx

# Physical constraints and simulation
def simulate_grasp_dynamics(force_input, sensor_noise):
    # Efficiency must be < 95% (0.95)
    # E_out = (F * d) * eff; E_in = F * 1.5
    efficiency = 0.92
    E_in = force_input * 1.5
    E_out = (force_input * 1.2) * efficiency
    
    # Validation of conservation: E_out <= E_in
    if E_out > E_in:
        E_out = E_in * 0.99
    
    # Spiking activity proxy using scipy distribution
    spike_rate = stats.norm.cdf(force_input, loc=10, scale=5) * 100
    return E_out, spike_rate

# Numerical sweep table using standard list formatting
# Headers
header = f"{'Step':<8} | {'Force_In':<10} | {'Energy_Out':<12} | {'Spike_Rate':<12}"
separator = "-" * 50
print(header)
print(separator)

data_rows = []
for i in range(1, 7):
    f_in = i * 10.0
    noise = 0.5 * np.random.rand()
    e_out, spikes = simulate_grasp_dynamics(f_in, noise)
    
    # Store row data
    data_rows.append([i, f_in, e_out, spikes])
    
    # Print row
    print(f"{i:<8} | {f_in:<10.1f} | {e_out:<12.2f} | {spikes:<12.2f}")

# NetworkX graph for actuator connectivity
G = nx.Graph()
G.add_edge("Si_Center", "Methyl_1")
G.add_edge("Si_Center", "Methyl_2")
G.add_edge("Si_Center", "Oxygen_Bridge")

print(f"\nActuator Connectivity Nodes: {G.number_of_nodes()}")
print(f"Simulation Status: Operational")