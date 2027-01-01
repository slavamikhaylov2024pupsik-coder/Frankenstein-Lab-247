import numpy as np
import pandas as pd
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_system_cycle(degradation_rate):
    # E_in = Energy absorbed from environment (J)
    # E_out = Energy used for structural repair + neuron signaling (J)
    # Efficiency is capped at 0.95
    e_in = 1.0 
    e_out = e_in * (1 - degradation_rate) * 0.95
    return e_out

def run_simulation():
    # Setup spiking neuron monitor
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-v_rest) + I)/tau : volt
    I : volt
    v_rest : volt
    '''
    G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV')
    G.v = -70*mV
    G.v_rest = -70*mV
    
    # Simulation Sweep
    sweep_data = []
    rates = np.linspace(0.05, 0.5, 6)
    
    for r in rates:
        e_out = validate_system_cycle(r)
        spike_monitor = SpikeMonitor(G)
        run(10*ms)
        n_spikes = len(spike_monitor.t)
        sweep_data.append({
            "Degradation_Rate": round(r, 3),
            "Energy_Out": round(e_out, 4),
            "Spike_Count": n_spikes,
            "System_Stability": "Stable" if e_out > 0.1 else "Critical"
        })
        
    return pd.DataFrame(sweep_data)

# SMILES for the catalytic ligand (Example: Rigid/Fluid scaffold)
ligand_smiles = "C1=CC=C(C=C1)C(=O)O.C2=CC=CC=C2" 
mol = Chem.MolFromSmiles(ligand_smiles)
mw = Descriptors.MolWt(mol)

results = run_simulation()
print(f"Molecular Weight: {mw}")
print(results.to_string(index=False))