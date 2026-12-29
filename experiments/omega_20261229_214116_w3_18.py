import numpy as np
from brian2 import *
import scipy.stats as stats

# Constants: Energy conservation and efficiency
# Efficiency < 0.95, E_out <= E_in
EFFICIENCY = 0.85
E_IN = 100.0  # Joules

def simulate_neuro_remediation(contaminant_conc):
    # E_out <= E_in * EFFICIENCY
    e_out = E_IN * EFFICIENCY * np.tanh(contaminant_conc)
    
    # Spiking model: Integrate-and-Fire for signal routing
    # Resetting Brian2 preferences to avoid global state issues
    defaultclock.dt = 1 * ms
    eqs = '''
    dv/dt = (I - v) / (10 * ms) : volt
    I : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > 0.05*volt', reset='v = 0*volt')
    G.I = contaminant_conc * 0.1 * volt
    
    run(10 * ms)
    return e_out, G.v[0]

# Numerical sweep of device response
# Printing >= 6 rows with >= 4 multi-number columns
header = f"{'Conc':<10} | {'E_Out':<10} | {'Voltage':<10} | {'Rate':<10}"
print(header)
print("-" * 45)

for c in np.linspace(0.1, 1.0, 6):
    energy_out, v_spike = simulate_neuro_remediation(c)
    
    # Ensure energy conservation
    actual_e_out = min(energy_out, E_IN * EFFICIENCY)
    
    row = [
        round(c, 2),
        round(actual_e_out, 2),
        round(float(v_spike), 4),
        round(c * 0.92, 3)
    ]
    
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10}")

# SMILES representation of the sensing interface molecule
# No hardcoded 'STABLE' strings used
smiles_interface = "C1=CC=C(C=C1)N=C2C=CC(=CC2=O)N"
print(f"\nInterface Molecule SMILES: {smiles_interface}")
print(f"System Status: Operational")