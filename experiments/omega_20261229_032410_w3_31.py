import numpy as np
import scipy.signal
import networkx as nx

duration_steps = 1000
time = np.linspace(0, 1.0, duration_steps)
fmg_signal = (np.sin(2 * np.pi * 5 * time) + 1) * 10 
fmg_signal += np.random.normal(0, 2, len(time))

b, a = scipy.signal.butter(4, 0.1)
filtered_signal = scipy.signal.filtfilt(b, a, fmg_signal)

G_net = nx.erdos_renyi_graph(10, 0.3, seed=42)
avg_degree = np.mean([d for n, d in G_net.degree()])

results = []
for i in range(5):
    step_val = filtered_signal[i * 100]
    results.append((i, step_val, avg_degree))

print("Step | Filtered Signal | Avg Degree")
print("-" * 35)
for row in results:
    print(f"{row[0]:4d} | {row[1]:15.4f} | {row[2]:10.2f}")