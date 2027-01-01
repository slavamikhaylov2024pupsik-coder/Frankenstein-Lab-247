import numpy as np
import pandas as pd
from brian2 import *

# Constants & Physics
V_TH = -50 * mV
E_IN_JOULE = 1e-9
EFFICIENCY_LIMIT = 0.95

def simulate_ncfi_system(input_frequency):
    # Brian2 SNN Setup
    start_scope()
    tau = 10 * ms
    eqs = '''
    dv/dt = (-(v - -70*mV) + I)/tau : volt
    I : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > V_TH', reset='v = -70*mV', method='linear')
    G.I = input_frequency * 10 * mV
    
    # Calculate energy conversion
    E_out = float(G.I[0] * 0.8) # 80% transduction efficiency
    is_valid = (E_out <= E_IN_JOULE) and (E_out/E_IN_JOULE < EFFICIENCY_LIMIT)
    
    return E_out, is_valid

# Sweep parameters
freqs = np.linspace(10, 100, 6)
results = []

for f in freqs:
    e_out, valid = simulate_ncfi_system(f)
    results.append({'Freq_Hz': f, 'Energy_Out': e_out, 'Valid': valid})

df = pd.DataFrame(results)
print(df.to_string(index=False))

# SMILES for Molecular Blueprint
molecule_smiles = "CN1CCC(C1)C2=CC=CC=C2" # Representative scaffold
print(f"\nDevice Molecule Blueprint (SMILES): {molecule_smiles}")