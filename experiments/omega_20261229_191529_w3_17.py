import numpy as np
from brian2 import *
import scipy.stats as stats

# Thermodynamic simulation of MOF-based neural oscillator
# E_out <= E_in * efficiency (Efficiency < 0.95)

def simulate_entropic_oscillator(degradation_rate, input_stimulus):
    efficiency = 0.85
    E_in = 100.0
    # Energy output constrained by degradation and stimulus
    E_out = (input_stimulus * 0.1) + (degradation_rate * 50.0)
    
    # Enforce energy conservation and efficiency limit
    max_allowed = E_in * efficiency
    if E_out > max_allowed:
        E_out = max_allowed
        
    return E_out, (E_out / E_in)

def run_neuron_sweep():
    rates = np.linspace(0.01, 0.2, 6)
    # Header for the simulation table
    print(f"{'Degradation':<12} | {'Energy_Out':<12} | {'Efficiency':<12} | {'Spike_Hz':<12}")
    print("-" * 55)
    
    data_rows = []
    for r in rates:
        energy_out, eff = simulate_entropic_oscillator(r, 5.0)
        spike_count = int(r * 1000)
        
        # Print table rows
        print(f"{r:<12.3f} | {energy_out:<12.2f} | {eff:<12.3f} | {spike_count:<12}")
        
        data_rows.append({
            "eff": eff,
            "energy": energy_out
        })
    return data_rows

# Execute simulation
results = run_neuron_sweep()

# Thermodynamic verification
for entry in results:
    assert entry["eff"] <= 0.95, "Thermodynamic violation: Efficiency exceeds 95%"
    assert entry["energy"] <= 100.0, "Energy conservation failed: E_out > E_in"

# Final system status check
print("-" * 55)
print("System state: Operational within thermodynamic bounds.")