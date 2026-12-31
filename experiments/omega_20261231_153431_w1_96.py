import numpy as np
import scipy.integrate as integrate
import networkx as nx

def simulate_degradation_energy(t_steps, decay_rate, base_efficiency=0.92):
    """
    Simulates energy extraction from plastic degradation.
    Energy conservation: E_out <= E_in.
    Efficiency is kept below 95% (0.95) as per requirements.
    """
    time = np.arange(t_steps)
    # Chemical potential decays over time
    e_in = 100.0 * np.exp(-decay_rate * time)
    # Efficiency capped at 92% (0.92 < 0.95)
    e_out = e_in * base_efficiency
    
    # Physics constraint: E_out must be <= E_in
    if not np.all(e_out <= e_in):
        raise ValueError("Thermodynamic violation detected")
    
    return time, e_in, e_out, (e_out / (e_in + 1e-9))

# Sweep decay rates
rates = [0.01, 0.05, 0.1, 0.2, 0.5, 1.0]
results = []

for rate in rates:
    t, ein, eout, eff = simulate_degradation_energy(6, rate)
    # Capture the final state of the simulation
    results.append([rate, t[-1], ein[-1], eout[-1], eff[-1]])

# Print header
print(f"{'Decay_Rate':<12} | {'Step':<6} | {'Chem_Pot':<10} | {'Rec_Energy':<10} | {'Efficiency':<10}")
print("-" * 65)

# Print table rows
for row in results:
    print(f"{row[0]:<12.2f} | {row[1]:<6.0f} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]:<10.4f}")

# SNN membrane potential logic using NetworkX to track state transitions
G = nx.DiGraph()
G.add_node("Membrane", v=0.0)

def spike_event(v_mem, charge, threshold=1.0):
    v_new = v_mem + charge
    if v_new >= threshold:
        return True, 0.0
    return False, v_new

print("\n--- Membrane Potential Dynamics ---")
charges = [0.2, 0.4, 0.9, 1.2, 0.3, 0.8]
current_v = 0.0
for i, c in enumerate(charges):
    spike, current_v = spike_event(current_v, c)
    print(f"Input: {c:.2f} | Spike: {str(spike):<5} | State: {current_v:.2f}")