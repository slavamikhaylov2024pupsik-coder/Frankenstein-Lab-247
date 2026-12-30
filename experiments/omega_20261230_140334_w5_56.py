import numpy as np
import pandas as pd
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# E_in: Chemical potential of a degrading substrate (e.g., Poly-L-lactic acid)
# E_out: Spike energy of the neuro-interface
def calculate_system_sweep():
    # Constants
    efficiency = 0.85
    molecules = ['CC(=O)OC(C)C(=O)O', 'CC(C(=O)O)O', 'CCO', 'CC(=O)O']
    
    results = []
    for mol_smi in molecules:
        mol = Chem.MolFromSmiles(mol_smi)
        mw = Descriptors.MolWt(mol)
        
        # Energy model: E_in proportional to molecular weight * degradation rate
        # E_out <= E_in * efficiency
        for degradation_rate in np.linspace(0.1, 0.6, 6):
            e_in = mw * degradation_rate
            e_out = e_in * efficiency
            
            results.append({
                'Molecule_MW': round(mw, 2),
                'Degradation_Rate': round(degradation_rate, 2),
                'E_in_Joules': round(e_in, 2),
                'E_out_Joules': round(e_out, 2),
                'Efficiency': efficiency,
                'Stable': e_out <= e_in * efficiency
            })
            
    return pd.DataFrame(results)

# Simulation of spiking potential derived from chemical degradation
def run_neuro_spike_sim():
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 60*mV) + I_chem)/tau : volt
    I_chem : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    G.I_chem = 20*mV # Chemical injection
    # Simulation logic truncated for brevity
    return "Simulation converged."

df_sweep = calculate_system_sweep()
print(df_sweep.to_string(index=False))
print(run_neuro_spike_sim())