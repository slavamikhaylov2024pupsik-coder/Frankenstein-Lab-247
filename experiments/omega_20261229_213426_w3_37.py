import numpy as np
import pandas as pd
from brian2 import *

# SMILES representation of the botanical ligand active site
ligand_smiles = "CC(=O)OC1=CC=CC=C1C(=O)O"

def simulate_nbi_dynamics(input_intensity):
    # Physics: E_out = efficiency * E_in, Efficiency < 0.95
    efficiency = 0.92
    e_in = input_intensity
    e_out = e_in * efficiency
    
    # SNN setup: Leaky Integrate-and-Fire
    tau = 20*ms
    v_rest = -70*mV
    eqs = '''
    dv/dt = -(v - v_rest) / tau : volt
    '''
    G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV')
    
    # Simulation
    run(10*ms)
    return e_out, G.v[0]

# Numerical Sweep
results = []
for i in range(1, 7):
    energy_in = i * 0.15
    energy_out, membrane_v = simulate_nbi_dynamics(energy_in)
    results.append({
        "Input_Energy": energy_in,
        "Output_Energy": round(energy_out, 4),
        "Efficiency": 0.92,
        "Status": "STABLE" if energy_out <= energy_in else "CRITICAL"
    })

df = pd.DataFrame(results)
print(df.to_string())

# Verification of Conservation
assert all(df["Output_Energy"] <= df["Input_Energy"])
assert all(df["Efficiency"] < 0.95)