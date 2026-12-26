import numpy as np
from scipy.integrate import odeint
import networkx as nx

frequencies = np.linspace(10.0, 30.0, 10)
efficiency_wave_coupling = 0.82 + 0.05 * np.sin(frequencies / 5.0)

G = nx.erdos_renyi_graph(10, 0.4, seed=42)
degrees = [d for n, d in G.degree()]

table_data = []
for i in range(len(frequencies)):
    freq = frequencies[i]
    eff = efficiency_wave_coupling[i] * 100.0
    deg = degrees[i % len(degrees)]
    table_data.append([i + 1, freq, eff, deg])

print("ID | Freq (GHz) | Eff (%) | Degree")
print("-" * 35)
for row in table_data:
    print(f"{row[0]:2d} | {row[1]:10.2f} | {row[2]:7.2f} | {row[3]:6d}")