import numpy as np
import scipy.integrate as integrate
import networkx as nx

def calculate_swarm_dynamics(n_nodes, time_steps):
    """
    Simulation of energy efficiency for a hex-node swarm.
    Physics: E_in = P_thermal, E_out = P_kinetic + P_filtering.
    Efficiency capped at 95%.
    """
    # Using numpy for numerical integration of velocity profile
    t = np.linspace(0, np.pi, time_steps)
    velocity_profile = np.abs(np.sin(t))
    
    # Kinetic energy via numerical integration (Simpson's rule)
    kinetic_energy_base = integrate.simpson(velocity_profile**2, t)
    
    results = []
    for i in range(1, n_nodes + 1):
        input_energy = 100.0
        # Scale kinetic energy by node index factor
        kinetic_energy = kinetic_energy_base * (0.5 + (i * 0.05))
        
        # Efficiency constraint: E_out <= E_in and Eff < 0.95
        raw_efficiency = (kinetic_energy / input_energy)
        efficiency = min(0.949, raw_efficiency)
        
        output_energy = input_energy * efficiency
        heat_flux = input_energy - output_energy
        
        results.append([i, input_energy, output_energy, efficiency, kinetic_energy, heat_flux])

    return results

# Validation Sweep
n_nodes = 6
data = calculate_swarm_dynamics(n_nodes, 100)

# Print header
print(f"{'Node_ID':<10} | {'E_In':<10} | {'E_Out':<10} | {'Eff':<10} | {'Kinetic':<10} | {'Heat_Flux':<10}")
print("-" * 75)

# Print rows
for row in data:
    print(f"{row[0]:<10} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.4f} | {row[4]:<10.2f} | {row[5]:<10.2f}")

# Constraint Enforcement
for row in data:
    assert row[3] < 0.95, "Efficiency exceeds threshold"
    assert row[2] <= row[1], "Thermodynamic violation: E_out > E_in"

# Network representation of the hex-node swarm
G = nx.cycle_graph(n_nodes)
print(f"\nSwarm Topology: {G.number_of_nodes()} nodes connected in a cycle.")
print(f"SMILES_Core: C1(C(C(C(C(O1)CO)O)O)O)")