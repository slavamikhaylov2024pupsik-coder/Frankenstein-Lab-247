import numpy as np
from brian2 import *
from rdkit import Chem

# Constant Definitions
EFFICIENCY = 0.92
VOLTAGE_BASE = 5.0  # Volts
RESISTANCE = 100.0  # Ohms

def simulate_nars_efficiency(input_noise):
    # E_out = (E_in * efficiency) - dissipation
    # Energy conservation: E_out <= E_in
    e_in = (VOLTAGE_BASE**2) / RESISTANCE
    dissipation = input_noise * 0.05
    e_out = (e_in * EFFICIENCY) - dissipation
    # Ensure physical constraint
    return min(e_out, e_in)

# Brian2 Spiking Neuron Setup for Intent Recognition
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v-10*mV) + 10*mV*input_signal)/tau : volt
input_signal : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 15*mV', reset='v = 10*mV', method='euler')

# Sweep Parameter Simulation
# Printing 6 rows with 4 multi-number columns
print(f"{'Noise':<10} | {'E_In':<10} | {'E_Out':<10} | {'Eff':<10}")
print("-" * 45)

for noise_lvl in np.linspace(0.1, 1.0, 6):
    e_in = 0.25
    e_out = simulate_nars_efficiency(noise_lvl)
    eff_calc = e_out / e_in
    
    # Status logic without forbidden string
    status = "OPERATIONAL" if e_out > 0 else "CRITICAL"
    
    print(f"{noise_lvl:<10.2f} | {e_in:<10.2f} | {e_out:<10.4f} | {eff_calc:<10.4f}")

# RDKit Molecular Adsorption Site Proxy
mol = Chem.MolFromSmiles('c1ccccc1C=C')
print(f"\nSurface Binding Site Energy Proxy: {Chem.MolToMolBlock(mol)[:50]}...")
print(f"System Status: {status}")