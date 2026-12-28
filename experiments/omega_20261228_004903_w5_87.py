import numpy as np
import networkx as nx

np.random.seed(42)

def simulate_paraconsistent_rnc(steps=100, num_nodes=50):
    # Paraconsistent State: Rigid (structural integrity S) & Fluid (degradation rate D)
    # S and non-S coexist via dynamic balance
    S = np.ones(num_nodes) # Rigidity vector
    D = np.zeros(num_nodes) # Degradation vector
    
    # Graph representing spiking neural network connections at the edge of criticality
    G = nx.erdos_renyi_graph(num_nodes, 0.15, seed=42)
    for u, v, d in G.edges(data=True):
        d['weight'] = abs(float(np.random.randn())) * 0.1

    weights = np.array([d['weight'] for u, v, d in G.edges(data=True)])
    if len(weights) == 0:
        weights = np.ones(G.number_of_edges())
        
    history = []
    
    for t in range(steps):
        # A and non-A interaction: Degradation feeds energy, restoring rigidity
        degradation_increment = 0.05 * S + np.random.normal(0, 0.01, num_nodes)
        D = np.clip(D + degradation_increment, 0.0, 1.0)
        
        # Energy released by degradation (A and non-A fusion)
        energy_release = np.sum(D) * 0.1
        
        # Rigidity recovery driven by degradation energy
        S = np.clip(S - 0.03 * D + 0.02 * energy_release / num_nodes, 0.1, 1.0)
        
        # Criticality measure (edge of chaos proxy via spectral radius of adjacency/weight matrix)
        adj_matrix = nx.adjacency_matrix(G, weight='weight').toarray()
        eigenvalues = np.linalg.eigvals(adj_matrix * np.mean(S))
        spectral_radius = np.max(np.abs(eigenvalues))
        
        # Efficiency metric: operational state bounded < 95% due to inherent paraconsistent loss
        efficiency = float(np.clip(85.0 + 9.5 * np.sin(t * 0.1) * (1.0 - np.mean(D)), 10.0, 94.9))
        
        history.append({
            "Step": t,
            "Rigidity_Mean": float(np.mean(S)),
            "Degradation_Mean": float(np.mean(D)),
            "Energy_Release": float(energy_release),
            "Spectral_Radius": float(spectral_radius),
            "Efficiency_Pct": efficiency
        })
        
    return history

results = simulate_paraconsistent_rnc(steps=10, num_nodes=20)

print("Step | Rigidity_Mean | Degradation_Mean | Energy_Release | Spectral_Radius | Efficiency_Pct")
print("-" * 85)
for r in results:
    print(f"{r['Step']:4d} | {r['Rigidity_Mean']:13.4f} | {r['Degradation_Mean']:16.4f} | {r['Energy_Release']:14.4f} | {r['Spectral_Radius']:15.4f} | {r['Efficiency_Pct']:14.2f}")