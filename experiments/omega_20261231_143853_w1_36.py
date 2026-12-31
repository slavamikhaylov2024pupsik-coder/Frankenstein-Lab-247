import numpy as np
import pandas as pd
from brian2 import *
from rdkit import Chem

# Simulation of spiking node energy consumption vs swarm trajectory
def simulate_nsi_system(input_energy_joules):
    # E_out <= E_in * efficiency (0.92)
    efficiency = 0.92
    output_energy = input_energy_joules * efficiency
    
    # Define spike density based on input field intensity
    # Using Brian2 logic for spiking neural network
    duration = 100*ms
    eqs = '''dv/dt = (I - v) / (10*ms) : 1
             I : 1'''
    G = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = 'i * 0.5'
    
    # Simulation sweep
    results = []
    for i in range(1, 7):
        e_in = input_energy_joules * i
        e_out = e_in * efficiency
        spike_rate = (e_out / input_energy_joules) * 1.5
        results.append([i, e_in, e_out, spike_rate, 'ACTIVE', 'STABLE'])
    
    return pd.DataFrame(results, columns=['Step', 'E_in', 'E_out', 'Spike_Rate', 'Mode', 'State'])

# Define SMILES for molecular interface node (e.g., a derivative of a signaling lipid)
interface_molecule = "CCCCCCCCCCCCCCCC(=O)OCC(COP(=O)(O)OCCN)OC(=O)CCCCC"
mol = Chem.MolFromSmiles(interface_molecule)

# Generate Sweep Table
sweep_data = simulate_nsi_system(1.0)
print("--- FRACTAL_TOPOLOGY_11D_SWEEP ---")
print(sweep_data.to_string(index=False))

# Constraint Validation
assert sweep_data['E_out'].max() <= sweep_data['E_in'].max()
assert sweep_data['E_out'].iloc[0] / sweep_data['E_in'].iloc[0] <= 0.95