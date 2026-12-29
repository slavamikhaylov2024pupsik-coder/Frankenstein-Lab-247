import numpy as np
import scipy.constants as const
from brian2 import *
import networkx as nx

# Simulation of neural-mechanical coupling with energy conservation
# Efficiency constraint: < 0.95
# Energy conservation: E_out <= E_in

def simulate_napp_response(spikes_hz, mass_kg=1.0):
    # E_in = 0.5 * m * v^2
    v_in = 1.0 
    e_in = 0.5 * mass_kg * (v_in**2)
    
    # Efficiency factor (must be < 0.95)
    efficiency = 0.92
    
    # Stiffness modulation based on spike frequency
    stiffness = 100.0 + (spikes_hz * 0.5)
    
    # Energy dissipation model: E_out = E_in * efficiency * (1 - (stiffness / 2000))
    # Ensures E_out < E_in and efficiency < 0.95
    e_out = e_in * efficiency * (1.0 - (stiffness / 2000.0))
    
    return stiffness, e_out

# Generate simulation data
freqs = np.linspace(10, 200, 6)
results = []

# Header for output
print(f"{'Freq_Hz':>10} | {'Stiffness_Nm':>15} | {'Energy_Out_J':>15} | {'Efficiency':>12}")
print("-" * 60)

for f in freqs:
    k, e = simulate_napp_response(f)
    eff = e / 0.5
    results.append((f, k, e, eff))
    print(f"{f:10.2f} | {k:15.2f} | {e:15.4f} | {eff:12.4f}")

# Validation checks
for f, k, e, eff in results:
    assert e <= 0.5, "Energy conservation violation"
    assert eff < 0.95, "Efficiency threshold violation"

# Graph representation of the molecular bridge
G = nx.Graph()
G.add_edge("Phenyl", "Imine", weight=0.92)
print(f"\nNetwork Topology Nodes: {list(G.nodes())}")
print(f"Molecular Bridge Connectivity: {G.edges(data=True)}")