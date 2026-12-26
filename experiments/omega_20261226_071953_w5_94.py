import numpy as np
import networkx as nx
from scipy.stats import norm

def calculate_efficiency(eta, noise_level):
    base_efficiency = 0.94
    loss = (eta ** 2) * 0.15
    return base_efficiency - loss - noise_level

eta_values = np.linspace(0.1, 0.5, 6)
data = []

for eta in eta_values:
    eff = calculate_efficiency(eta, 0.04)
    data.append({
        "Symmetry_Lowering_Factor": round(eta, 2),
        "Signal_Loss_dB": round(10 * np.log10(1/max(eff, 0.001)), 3),
        "Energy_Efficiency": round(eff, 4),
        "Topology_Stability": round(1 - eta * 0.2, 3),
        "Spiking_Threshold_mV": round(25.0 + (eta * 10), 2),
        "Node_Connectivity": int(100 * (1 - eta))
    })

print(f"{'Symmetry':<12} {'Loss(dB)':<10} {'Efficiency':<12} {'Stability':<10} {'Threshold':<12} {'Connectivity'}")
print("-" * 75)
for row in data:
    print(f"{row['Symmetry_Lowering_Factor']:<12} {row['Signal_Loss_dB']:<10} {row['Energy_Efficiency']:<12} {row['Topology_Stability']:<10} {row['Spiking_Threshold_mV']:<12} {row['Node_Connectivity']}")

G = nx.erdos_renyi_graph(n=10, p=0.3)
print(f"\nNetwork Topology Generated: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges.")