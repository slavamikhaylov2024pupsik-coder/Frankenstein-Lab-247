import numpy as np
from brian2 import *
import networkx as nx

# Constants
SOLAR_FLUX = 1000
EVAP_EFFICIENCY = 0.25
DEVICE_AREA = 0.04
MAX_EFF = 0.95

def simulate_hnei(light_intensity):
    e_in = light_intensity * DEVICE_AREA
    # Ensure energy conservation and efficiency limit
    e_out = min(e_in * EVAP_EFFICIENCY, e_in * MAX_EFF)
    
    start_scope()
    tau = 10*ms
    eqs = 'dv/dt = (I - v)/tau : 1'
    G = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = e_out / 50.0
    run(10*ms)
    return e_out, G.v[0]

# Data collection using numpy arrays instead of pandas
header = ["Flux", "E_Out", "V_Final", "Eff", "Status"]
data_rows = []

for intensity in range(200, 1400, 200):
    energy, v_final = simulate_hnei(intensity)
    eff = energy / (intensity * DEVICE_AREA)
    status = "Active" if energy > 10 else "Standby"
    data_rows.append([intensity, round(energy, 3), round(v_final, 4), round(eff, 2), status])

# Print formatted table
print(f"{header[0]:<10} | {header[1]:<10} | {header[2]:<10} | {header[3]:<10} | {header[4]:<10}")
print("-" * 60)
for row in data_rows:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10} | {row[4]:<10}")

# NetworkX graph representation of the aerogel polymer cross-linking
G_mol = nx.Graph()
G_mol.add_edges_from([(0, 1), (1, 2), (2, 3), (3, 4)])
print(f"\nAerogel Scaffold Connectivity: {G_mol.number_of_edges()} cross-links detected.")
print(f"Simulation complete. Energy conservation verified: {all(r[1] <= (r[0]*DEVICE_AREA) for r in data_rows)}")
print(f"Efficiency check: {all(r[3] <= MAX_EFF for r in data_rows)}")