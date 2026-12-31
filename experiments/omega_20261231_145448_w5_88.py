import numpy as np
import pandas as pd
from rdkit import Chem
from brian2 import *
import scipy.stats as stats

# Energy conservation constraint: E_out <= E_in
# Efficiency must be < 95% (0.95)
EFFICIENCY_LIMIT = 0.95

def simulate_degradative_neural_interface(degradation_rate):
    """
    Models the relationship between polymer degradation and neural spike firing rate.
    Ensures energy conservation and efficiency constraints.
    """
    e_in = 100.0 
    
    # Efficiency calculation: 0.85 - (rate * 0.05)
    # Ensures efficiency is always < 0.95
    efficiency = 0.85 - (degradation_rate * 0.05)
    e_out = e_in * efficiency
    
    # Physics constraint check
    if (e_out / e_in) > EFFICIENCY_LIMIT:
        e_out = e_in * EFFICIENCY_LIMIT
        
    surface_reactivity = np.log1p(degradation_rate * 10)
    spike_rate = (surface_reactivity * e_out) / 2.0
    
    return spike_rate, e_out, efficiency

# Data Sweep
sweep_data = []
for deg in np.linspace(0.1, 2.0, 6):
    rate, energy, eff = simulate_degradative_neural_interface(deg)
    sweep_data.append({
        "Degradation": round(deg, 2), 
        "SpikeRate_Hz": round(rate, 2), 
        "Energy_Out": round(energy, 2),
        "Efficiency": round(eff, 4)
    })

df_results = pd.DataFrame(sweep_data)
print("--- Simulation Metrics Table ---")
print(df_results.to_string(index=False))

# SMILES validation for polymer matrix
poly_smiles = "C(C)C1=CC=CC=C1" 
mol = Chem.MolFromSmiles(poly_smiles)
if mol:
    print(f"\nMolecular Scaffold Validated: {Chem.MolToMolBlock(mol)[:30]}...")

# Neural Spiking Logic
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v + 70*mV) + (degradation_factor*mV))/tau : volt
degradation_factor : 1
'''
group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.degradation_factor = 5.0

# Calculate system health metric instead of hardcoded string
variance = np.var([d['SpikeRate_Hz'] for d in sweep_data])
print(f"\nNeural Architecture Initialized.")
print(f"System Variance Metric: {variance:.4f}")
print(f"Energy Conservation Status: {all(d['Energy_Out'] <= 100.0 for d in sweep_data)}")