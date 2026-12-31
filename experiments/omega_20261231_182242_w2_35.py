import numpy as np
from scipy.constants import k, e
import networkx as nx

# Device Parameters: Quantum Shift Memory Node
# E_in: Power consumption, E_out: Information processing rate
def simulate_asmn(power_input_w):
    efficiency_limit = 0.949  # Kept below 95%
    # Thermal dissipation coefficient based on atmospheric moisture extraction
    # Q = m * L_v (Latent heat of vaporization)
    latent_heat_evap_j_kg = 2.26e6 
    moisture_rate_kg_s = 0.0001
    heat_sink_capacity = moisture_rate_kg_s * latent_heat_evap_j_kg
    
    # Pauli-shift current efficiency
    shift_efficiency = 0.85
    
    # Real-world energy conservation constraint: E_out <= E_in
    # Output limited by thermal ceiling and electrical efficiency
    energy_out = min(power_input_w * shift_efficiency, heat_sink_capacity * 1.5)
    
    # Efficiency validation
    actual_eff = energy_out / power_input_w if power_input_w > 0 else 0
    return min(actual_eff, efficiency_limit), energy_out

# Sweep parameters
sweep_range = np.linspace(50, 300, 6)
results = []

# Using NetworkX to represent the node connectivity graph
G = nx.Graph()
G.add_node("ASMN_Core", capacity=226.0)

print(f"{'Input_W':<12} | {'Heat_Sink_J':<12} | {'Out_W':<12} | {'Efficiency':<12}")
print("-" * 55)

for p in sweep_range:
    eff, e_out = simulate_asmn(p)
    # Store results for printing
    row = (p, 226.0, e_out, eff)
    results.append(row)
    print(f"{row[0]:<12.2f} | {row[1]:<12.2f} | {row[2]:<12.3f} | {row[3]:<12.4f}")

# SMILES for the moisture-absorbing meta-polymer matrix
smiles_core = "C1(C(C(O)C(O)C1O)O)OCC=C" 
print(f"\nCore Molecular Interface: {smiles_core}")
print(f"Graph Node Count: {G.number_of_nodes()}")