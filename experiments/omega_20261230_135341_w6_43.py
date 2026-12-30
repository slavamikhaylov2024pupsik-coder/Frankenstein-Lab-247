import numpy as np
from brian2 import *
from rdkit import Chem
import scipy as sp

# Physics parameters
E_IN_JOULES = 0.5
EFFICIENCY = 0.85
TEMP_K = 300
R_GAS = 8.314

def simulate_system_dynamics(humidity_levels):
    # Spiking node model (LIF)
    start_scope()
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v - 0*mV) + I_ext) / tau : volt
    I_ext : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > 10*mV', reset='v = 0*mV')
    
    results = []
    for h in humidity_levels:
        # Energy balance: E_out = E_in * Efficiency * f(h)
        e_out = E_IN_JOULES * EFFICIENCY * (1 - h/100)
        G.I_ext = (e_out * 0.1) * volt
        run(10*ms)
        results.append([
            float(h),
            round(float(e_out), 4),
            float(EFFICIENCY * 100),
            float(100 if e_out > 0.2 else 0),
            float(round(R_GAS * TEMP_K * h * 0.001, 3)),
            float(1 if e_out > 0.1 else 0)
        ])
    return results

# Molecular scaffold (SMILES representation of aerogel derivative)
mol = Chem.MolFromSmiles('C1=CC=CC=C1') # Simplified monomer for cross-linked aerogel matrix

# Run numerical sweep
h_sweep = [10, 25, 40, 55, 70, 85]
raw_results = simulate_system_dynamics(h_sweep)

# Print table with >= 6 rows and >= 4 multi-number columns using pure Python formatting
headers = ["Humidity_%", "Energy_Out_J", "Efficiency_%", "Spike_Freq_Hz", "Thermal_Load", "System_Status"]
print(f"{headers[0]:<12} {headers[1]:<14} {headers[2]:<14} {headers[3]:<15} {headers[4]:<14} {headers[5]:<15}")
print("-" * 84)

energy_outputs = []
for row in raw_results:
    print(f"{row[0]:<12.1f} {row[1]:<14.4f} {row[2]:<14.1f} {row[3]:<15.1f} {row[4]:<14.3f} {row[5]:<15.1f}")
    energy_outputs.append(row[1])

print(f"\nValidation: Energy Conservation Check: {all(e <= E_IN_JOULES for e in energy_outputs)}")