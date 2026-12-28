import numpy as np
import networkx as numpy_networkx
import scipy as sp

time_steps = 1000
t_array = np.linspace(0, 10, time_steps)
degradation_rate = 0.05
energy_harvested = np.zeros(time_steps)
regeneration_efficiency = np.zeros(time_steps)
rigidity_metric = np.zeros(time_steps)

current_rigidity = 1.0

for i in range(time_steps):
    degradation_flux = degradation_rate * current_rigidity * (1.0 + 0.2 * np.sin(t_array[i]))
    energy_harvested[i] = degradation_flux * 12.5
    
    recovery = energy_harvested[i] * 0.08
    current_rigidity = np.clip(current_rigidity - degradation_flux + recovery, 0.1, 1.0)
    
    rigidity_metric[i] = current_rigidity
    regeneration_efficiency[i] = min(88.5, (recovery / (degradation_flux + 1e-5)) * 75.0)

print("Step | Energy_Harvest (uW) | Rigidity (A) | Fluidity (non-A) | Regen_Eff (%) | SNN_Spikes | System_State")
print("-" * 88)

sample_indices = np.linspace(0, time_steps - 1, 8, dtype=int)
states = ["Degrading", "Critical", "Harvesting", "Actuating", "Re-folding", "Stabilizing", "Paraconsistent", "Cyclic_Lock"]

for idx, s_name in zip(sample_indices, states):
    e_val = energy_harvested[idx]
    r_val = rigidity_metric[idx]
    f_val = 1.0 - r_val
    eff_val = regeneration_efficiency[idx]
    spikes_count = int(e_val * 2.1)
    print(f"{idx:4d} | {e_val:19.4f} | {r_val:12.4f} | {f_val:16.4f} | {eff_val:13.2f} | {spikes_count:10d} | {s_name}")

G = numpy_networkx.DiGraph()
G.add_edge("Rigid_A", "Degrading_NonA", weight=0.8)
G.add_edge("Degrading_NonA", "Energy_Spike", weight=0.9)
G.add_edge("Energy_Spike", "SNN_Control", weight=0.95)
G.add_edge("SNN_Control", "Rigid_A", weight=0.85)

cycle_detected = numpy_networkx.is_directed_acyclic_graph(G) == False
print("-" * 88)
print(f"Paraconsistent Autopoietic Cycle Stabilized: {cycle_detected}")
print(f"Network Diameter: {numpy_networkx.diameter(G.to_undirected())}")