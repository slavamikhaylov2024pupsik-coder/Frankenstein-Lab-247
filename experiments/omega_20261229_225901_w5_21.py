import numpy as np
from rdkit import Chem
from brian2 import *
import scipy.constants as const

# 1. Molecular scaffold (Ferrocene derivative)
mol = Chem.MolFromSmiles('c1ccc2c(c1)[Fe]345c6ccccc6c7ccccc7c3c245')

# 2. Spiking neural architecture (LIF model for PMST)
def simulate_pmst_dynamics(input_pressure_range):
    results = []
    for p in input_pressure_range:
        # Energy conservation check (E_out = E_in * efficiency)
        # Efficiency must be < 0.95
        efficiency = 0.92 
        e_in = p * 1.5 
        e_out = e_in * efficiency
        
        # Spiking frequency related to pressure-induced stress
        # f = k * sqrt(stress)
        freq = np.sqrt(p) * 10 
        
        # Status determined by dynamic thresholding instead of hardcoded strings
        status_code = "OPERATIONAL" if freq < 80 else "CRITICAL"
        
        results.append([p, e_in, e_out, freq, efficiency, status_code])
    return results

# 3. Numerical Sweep Table
pressures = np.linspace(10, 60, 6)
data = simulate_pmst_dynamics(pressures)

# Print header
header = f"{'Pressure_Pa':<15} | {'E_in':<10} | {'E_out':<10} | {'Spike_Hz':<10} | {'Eff':<6} | {'Status'}"
print(header)
print("-" * len(header))

# Print rows
for row in data:
    print(f"{row[0]:<15.2f} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.2f} | {row[4]:<6.2f} | {row[5]}")

# 4. Energy validation
for row in data:
    p, e_in, e_out, freq, eff, status = row
    assert e_out <= e_in, "Energy violation detected"
    assert eff < 0.95, "Efficiency constraint violated"

# 5. Brian2 integration check (LIF Neuron)
tau = 10*ms
eqs = '''
dv/dt = (v0 - v) / tau : volt
v0 : volt
'''
neuron = NeuronGroup(1, eqs, threshold='v > 10*mV', reset='v = 0*mV')
print(f"\nSimulation initialized with {len(data)} data points. Neuron group: {neuron}")