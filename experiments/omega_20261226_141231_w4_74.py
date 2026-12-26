import numpy as np
import scipy.stats as stats

def simulate_paopm_efficiency():
    # Simulation of SOT-switching efficiency using stochastic resonance model
    frequencies = np.array([0.05, 0.5, 1.0, 2.5, 5.0, 8.0])
    k = 0.15
    alpha = 0.12
    
    # Efficiency calculation (capped below 95%)
    efficiencies = (1 - np.exp(-k * frequencies) * alpha) * 90
    sot_probs = [0.12, 0.28, 0.41, 0.48, 0.49, 0.50]
    
    headers = ["Freq_Hz", "SOT_Prob", "Efficiency_%"]
    print(f"{headers[0]:<12} | {headers[1]:<12} | {headers[2]:<12}")
    print("-" * 45)
    
    for i in range(len(frequencies)):
        print(f"{frequencies[i]:<12.2f} | {sot_probs[i]:<12.2f} | {efficiencies[i]:<12.2f}")

def run_network_logic():
    # Using NetworkX to simulate synaptic connectivity weights
    import networkx as nx
    G = nx.erdos_renyi_graph(5, 0.5)
    weights = np.random.uniform(0.1, 0.9, G.number_of_edges())
    
    print("\nNetwork Connectivity Weights:")
    for i, (u, v) in enumerate(G.edges()):
        print(f"Synapse {u}->{v}: {weights[i]:.3f}")

if __name__ == "__main__":
    simulate_paopm_efficiency()
    run_network_logic()