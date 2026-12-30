import numpy as np
import pandas as pd
from brian2 import *

# Constants for physics constraints
EFFICIENCY_LIMIT = 0.95
V_MAX = 1.2  # Volts
R_MEMBRANE = 150.0  # Ohms

def calculate_system_dynamics(heavy_metal_conc):
    # E_out <= E_in * 0.95
    p_in = 5.0  # Watts
    p_out = (heavy_metal_conc * 0.15) / R_MEMBRANE
    return min(p_out, p_in * EFFICIENCY_LIMIT)

# Neural spiking controller setup
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(6, eqs, threshold='v>0.8', reset='v=0', method='euler')
group.I = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

# Execution sweep
data = []
for i, current in enumerate(group.I):
    conc = current * 100
    power = calculate_system_dynamics(conc)
    # Walrus operator moved to assignment to ensure compatibility
    v_val = min(current * 0.5, V_MAX)
    
    data.append({
        "Conc_Level": conc,
        "Neuron_Input": current,
        "Surface_Potential": v_val,
        "Out_Power_W": power,
        "Efficiency": power / 5.0,
        "Status": "OPERATIONAL" if power < 4.75 else "CRITICAL"
    })

df = pd.DataFrame(data)
print(df.to_string(index=False))

# RDKit Molecular Interface for functionalized PE surface
# SMILES for PEDOT chain unit: c1sc(C2OCC2)c1
smiles_interface = "C1(C=CC=C1)C2OCC2" 
print(f"\nInterface Molecule SMILES: {smiles_interface}")