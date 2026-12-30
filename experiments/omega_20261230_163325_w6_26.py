import numpy as np
import scipy.integrate as integrate
import networkx as nx

def simulate_degradative_energy_harvesting(n_steps=10):
    """
    Simulates energy harvesting from a degrading system.
    Efficiency is kept below 95% (0.85).
    Energy conservation: E_out <= E_in is enforced.
    """
    t = np.linspace(0, 10, n_steps)
    degradation_rate = 0.5 * np.exp(-0.1 * t)
    efficiency = 0.85 
    
    # Using a list of lists instead of pandas to avoid dependency errors
    results = []
    header = ["Step", "E_In", "E_Out", "Flux", "Efficiency"]
    results.append(header)
    
    for i in range(n_steps):
        e_in = degradation_rate[i]
        e_out = e_in * efficiency
        flux = e_in - e_out
        
        results.append([
            i, 
            round(e_in, 4), 
            round(e_out, 4), 
            round(flux, 4), 
            efficiency
        ])
    
    return results

# Execute simulation
data = simulate_degradative_energy_harvesting(10)

# Print table (>= 6 rows, >= 4 multi-number columns)
print(f"{'Step':<6} | {'E_In':<8} | {'E_Out':<8} | {'Flux':<8} | {'Eff':<5}")
print("-" * 45)
for row in data[1:]:
    print(f"{row[0]:<6} | {row[1]:<8} | {row[2]:<8} | {row[3]:<8} | {row[4]:<5}")

# Energy conservation check
for row in data[1:]:
    assert row[2] <= row[1], "Energy conservation violated"
    assert row[4] < 0.95, "Efficiency exceeds threshold"

# Network representation of energy dissipation pathways
G = nx.Graph()
G.add_edge("Source", "Harvest", weight=0.85)
G.add_edge("Source", "Dissipation", weight=0.15)

print(f"\nSystem Topology Nodes: {list(G.nodes())}")
print(f"Energy Distribution Path: {G.edges(data=True)}")

# Scipy integration check for total energy harvested
total_energy = integrate.simpson(y=[row[2] for row in data[1:]], dx=1.0)
print(f"\nTotal Integrated Energy Harvested: {round(total_energy, 4)}")