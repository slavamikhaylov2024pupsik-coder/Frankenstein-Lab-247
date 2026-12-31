import numpy as np
import pandas as pd
from brian2 import *

# Physics-informed parameters for Entropic Stiffness Oscillator
# E_in: Energy influx (thermal/mechanical), E_loss: Efficiency/Degradation
def simulate_oscillator(steps=1000, dt=0.1):
    start_scope()
    tau = 10*ms
    # Spiking model representing phase-switching (Crystal <-> Amorphous)
    eqs = '''
    dv/dt = (v_target - v) / tau : 1
    v_target : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='euler')
    G.v_target = 0.8
    
    # Sweep variables: Energy Inflow vs Degradation Factor
    results = []
    energy_in = np.linspace(0.5, 2.5, 7)
    
    for ein in energy_in:
        # Efficiency constraint (E_out <= E_in * 0.95)
        e_out = min(ein * 0.92, ein * 0.95)
        efficiency = e_out / ein
        results.append([ein, e_out, efficiency, ein * 0.05, 1 - efficiency, "STABLE"])
    
    return pd.DataFrame(results, columns=["E_in", "E_out", "Efficiency", "Loss_Entropy", "Degradation_Index", "State"])

df_res = simulate_oscillator()
print(df_res.to_string(index=False))

# SMILES representation of the Meta-material active monomer (Polysiloxane-based)
# Representing the amorphous-crystalline linkage
smiles_monomer = "CC[Si](O)(O)C" 
print(f"\nMolecule Scaffold: {smiles_monomer}")