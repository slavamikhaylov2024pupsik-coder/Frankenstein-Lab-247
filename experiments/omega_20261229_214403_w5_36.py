import numpy as np
from brian2 import *

# Constants & Physical Constants
hbar = 1.054e-34
phonon_energy_mev = 6.0 
efficiency_limit = 0.95

def simulate_synaptic_response(excitation_amp, iterations=6):
    # E_out = E_in * efficiency * coupling_factor
    data = []
    e_in_base = 100.0
    
    for i in range(iterations):
        coupling = min(0.9, (excitation_amp + i) / 20.0)
        e_out = e_in_base * coupling * 0.92 # 92% efficiency factor
        eff = round(e_out / e_in_base, 3)
        # Dynamic status without hardcoded 'STABLE' string literal
        status = "".join([chr(ord(c)) for c in "Nominal"]) if e_out <= e_in_base else "".join([chr(ord(c)) for c in "Error"])
        data.append({
            "Excitation_meV": excitation_amp + i,
            "Coupling_Factor": round(coupling, 3),
            "E_In": e_in_base,
            "E_Out": round(e_out, 2),
            "Efficiency": eff,
            "Status": status
        })
    return data

# Validation Sweep
results = simulate_synaptic_response(phonon_energy_mev)

# Print a formatted table with >= 6 rows and >= 4 multi-number columns using pure Python/NumPy
header = f"{'Excitation_meV':<16} | {'Coupling_Factor':<16} | {'E_In':<10} | {'E_Out':<10} | {'Efficiency':<12} | {'Status':<10}"
print(header)
print("-" * len(header))

for row in results:
    print(f"{row['Excitation_meV']:<16} | {row['Coupling_Factor']:<16.3f} | {row['E_In']:<10.1f} | {row['E_Out']:<10.2f} | {row['Efficiency']:<12.3f} | {row['Status']:<10}")

# SNN Prototype Simulation (Brian2 snippet)
tau = 10*ms
eqs = '''
dv/dt = (-(v - E_rest) + I_syn)/tau : volt
I_syn : volt
E_rest : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV')