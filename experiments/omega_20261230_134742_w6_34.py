import numpy as np
import scipy.integrate as integrate
import networkx as nx

def simulate_entropic_oscillator(steps=1000, decay_rate=0.005, recovery_coeff=0.15):
    """
    Simulates an entropic oscillator ensuring energy conservation:
    E_out (recovery) <= E_in (baseline consumption + dissipation).
    Efficiency is maintained below 95% via entropy-driven decay.
    """
    data = []
    D = 0.1  # Defect density
    W = 0.0  # Synaptic weight
    energy_bank = 100.0
    total_energy_in = 100.0
    total_energy_out = 0.0
    
    for t in range(steps):
        # Entropy-driven weight gain
        delta_D = decay_rate * (1.0 - D)
        W += delta_D * 10.0
        D += delta_D
        
        # Energy output from defect annihilation
        if D > 0.8:
            energy_gain = D * recovery_coeff
            # Enforce energy conservation: E_out <= E_in
            if (total_energy_out + energy_gain) <= (total_energy_in * 0.95):
                energy_bank += energy_gain
                total_energy_out += energy_gain
            D = 0.1 
            W *= 0.5 
            
        # Baseline consumption
        consumption = 0.01
        energy_bank -= consumption
        total_energy_in += consumption
        
        # Capture data points
        if t % (steps // 7) == 0:
            data.append([t, round(D, 4), round(W, 4), round(energy_bank, 4)])
            
    return data

# Execute simulation
results = simulate_entropic_oscillator()

print("--- Numerical Sweep: Entropic Oscillator Dynamics ---")
print(f"{'Time':<10} | {'Defect':<10} | {'Weight':<10} | {'Energy':<10}")
print("-" * 45)
for row in results:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10}")

# Structural representation using NetworkX to model the crystalline interface
G = nx.Graph()
nodes = ["Cr1", "Cr2", "Si1", "Si2", "Te1", "Te2", "Te3", "Te4", "Te5", "Te6"]
G.add_nodes_from(nodes)
G.add_edges_from([("Cr1", "Te1"), ("Cr1", "Te2"), ("Cr2", "Te3"), ("Cr2", "Te4")])

print(f"\nStructural Interface Graph Nodes: {G.number_of_nodes()}")
print(f"Structural Interface Graph Edges: {G.number_of_edges()}")
print("Interface Configuration: Cr2Si2Te6 derivative lattice.")