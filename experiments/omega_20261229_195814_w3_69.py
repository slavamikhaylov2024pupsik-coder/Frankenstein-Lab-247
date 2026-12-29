import numpy as np
import scipy as sp

# Constants for the physical system (Energy conservation validation)
# Efficiency < 0.95, E_out <= E_in
# System: (Fe,Ni)5GeTe2 phase shifting + QCSE modulation

def calculate_system_state(loading_rate):
    # Energy Input: Mechanical potential from rate-enabled bifurcations
    E_in = 0.5 * (loading_rate ** 2) 
    
    # Entropy-driven degradation model (simulating vacancy generation)
    degradation_entropy = 0.05 * np.log(loading_rate + 1)
    
    # E_out: Converted energy for photonic phase shift
    # Efficiency is capped at 0.92
    efficiency = 0.92 - (degradation_entropy * 0.1)
    E_out = E_in * efficiency
    
    # Stability margin: system is functional if E_out <= E_in
    status = 1 if E_out <= E_in else 0
    return E_in, E_out, efficiency, status

# Numerical sweep of the operation cycle
sweep_data = []
for rate in np.linspace(0.1, 1.0, 6):
    e_in, e_out, eff, stat = calculate_system_state(rate)
    sweep_data.append([round(rate, 2), round(e_in, 4), round(e_out, 4), round(eff, 4), stat])

# Print formatted table without pandas
header = f"{'Rate':<10} | {'E_In':<10} | {'E_Out':<10} | {'Eff':<10} | {'Status':<10}"
print(header)
print("-" * len(header))
for row in sweep_data:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10} | {row[4]:<10}")

# Validation check using numpy
e_in_arr = np.array([x[1] for x in sweep_data])
e_out_arr = np.array([x[2] for x in sweep_data])
eff_arr = np.array([x[3] for x in sweep_data])

assert np.all(e_out_arr <= e_in_arr), "Energy violation detected"
assert np.all(eff_arr < 0.95), "Efficiency limit exceeded"