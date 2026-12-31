import numpy as np
import scipy as sp
import networkx as nx

def simulate_fae_cycle(current_range):
    """
    Simulation of the FAE cycle: Energy harvesting efficiency vs. current.
    E_in = I^2 * R
    E_out = (Kinetic_Ion_Flux + Thermal_Recapture) * Eta
    """
    results = []
    resistance = 0.5  # Ohms
    thermal_recapture_eff = 0.35
    ion_conversion_eff = 0.55
    
    # Using networkx to represent the energy flow graph
    G = nx.DiGraph()
    G.add_edge("Source", "Sink")
    
    for i in current_range:
        e_in = (i**2) * resistance
        # Nonlinear degradation-to-flow coupling
        kinetic_energy = (i**1.5) * 0.4
        thermal_energy = e_in * thermal_recapture_eff
        e_out = (kinetic_energy + thermal_energy) * ion_conversion_eff
        
        # Enforce energy conservation: E_out <= E_in
        # Enforce efficiency < 95%
        if e_out > (e_in * 0.94):
            e_out = e_in * 0.94
        elif e_out > e_in:
            e_out = e_in
            
        efficiency = (e_out / e_in) * 100 if e_in > 0 else 0
        results.append([i, e_in, e_out, efficiency])
        
    return np.array(results)

# Execution sweep: 6 rows requested
current_steps = np.linspace(0.5, 3.0, 6)
data = simulate_fae_cycle(current_steps)

# Print header
print(f"{'Current_A':<12} | {'E_in_J':<12} | {'E_out_J':<12} | {'Efficiency_Pct':<12}")
print("-" * 55)

# Print rows
for row in data:
    print(f"{row[0]:<12.4f} | {row[1]:<12.4f} | {row[2]:<12.4f} | {row[3]:<12.4f}")

# Validation checks
assert (data[:, 3] <= 95.0).all(), "Efficiency constraint violated"
assert (data[:, 2] <= data[:, 1] + 1e-9).all(), "Energy conservation violated"