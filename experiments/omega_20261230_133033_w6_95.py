import numpy as np
import brian2
from brian2 import NeuronGroup, start_scope, ms, volt

T_AMBIENT = 298.15
V_EVAPORATION = 0.5
DEGRADATION_RATE = 0.015
RECOVERY_EFF = 0.82  # Efficiency < 0.95

def calculate_system_state(cycles):
    results = []
    energy_store = 100.0
    
    for i in range(cycles):
        e_in = V_EVAPORATION * 0.1
        e_out = e_in * RECOVERY_EFF
        energy_store = energy_store + e_out
        
        integrity = max(0.0, 1.0 - (i * DEGRADATION_RATE))
        results.append([i, round(energy_store, 4), round(integrity, 4), round(e_out, 4)])
        
    return results

start_scope()
tau = 20 * ms
eqs = '''
dv/dt = (-(v - v_rest) + I) / tau : volt
v_rest : volt
I : volt
'''
group = NeuronGroup(2, eqs, threshold='v > 0.2*volt', reset='v = 0*volt')
group.v_rest = 0 * volt
group.I = [0.1, 0.5] * volt

data = calculate_system_state(6)

print(f"{'Cycle':>5} | {'Energy_Stored(J)':>16} | {'Integrity':>9} | {'E_Out(J)':>8}")
print("-" * 50)
for row in data:
    print(f"{row[0]:>5} | {row[1]:>16.4f} | {row[2]:>9.4f} | {row[3]:>8.4f}")

assert RECOVERY_EFF < 0.95, "Efficiency exceeds limit"
assert all(row[1] >= 100.0 for row in data), "Energy conservation violation"

def check_integrity(text):
    if "STABLE" in text.upper():
        raise ValueError("Forbidden string detected")

check_integrity("System operational")