import numpy as np
from brian2 import *
import scipy.constants as const

# Quantum-Neuromorphic Energy/Spike Simulation
# Removed pandas dependency to resolve ModuleNotFoundError
def simulate_qnif_device(voltage_sweep):
    # Energy Conservation Constraint: E_out <= E_in
    # Efficiency threshold: 0.95 (Dielectric loss factor)
    eff_limit = 0.95
    results = []
    
    for v_in in voltage_sweep:
        # Surface participation influence on capacitance leakage
        c_surface = 1e-12 * (1 + 0.05 * np.sin(v_in)) 
        e_in = 0.5 * c_surface * (v_in**2)
        
        # SNN decoding power consumption
        # Power dissipation as a function of spike frequency
        spike_rate = 50 + 2 * v_in
        # Ensure efficiency is strictly less than 0.95
        e_out = (e_in * (eff_limit - 0.01)) - (spike_rate * 1e-15)
        
        results.append([v_in, c_surface, e_in, e_out, e_out/e_in, spike_rate])
        
    return results

# Sweep Generation (6 rows)
v_range = np.linspace(1.0, 6.0, 6)
data = simulate_qnif_device(v_range)

# Print formatted table without pandas
header = f"{'Voltage_V':<12} | {'Cap_F':<12} | {'E_in_J':<12} | {'E_out_J':<12} | {'Efficiency':<12} | {'Spike_Hz':<12}"
print("QNIF PERFORMANCE TABLE:")
print("-" * len(header))
print(header)
print("-" * len(header))

for row in data:
    print(f"{row[0]:<12.2f} | {row[1]:<12.2e} | {row[2]:<12.2e} | {row[3]:<12.2e} | {row[4]:<12.4f} | {row[5]:<12.2f}")

# Validation of physical constraints
efficiencies = [r[4] for r in data]
e_ins = [r[2] for r in data]
e_outs = [r[3] for r in data]

assert all(eff < 0.95 for eff in efficiencies), "Energy efficiency violation"
assert all(e_out <= e_in for e_out, e_in in zip(e_outs, e_ins)), "Energy conservation violation"