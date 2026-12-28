import numpy as np
from brian2 import *
from rdkit import Chem
import pandas as pd

# Define the molecular stabilizer (SMILES)
stabilizer_smiles = "CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCOC(CO)COP(=O)(O)OCC(O)CO"
mol = Chem.MolFromSmiles(stabilizer_smiles)

def run_adaptation_simulation(stability_factor):
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 65*mV) + drift)/tau : volt
    drift : volt/second
    '''
    G = NeuronGroup(100, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.drift = (1 - stability_factor) * 0.1 * mV/ms
    
    # Record spikes to measure adaptation efficiency
    M = SpikeMonitor(G)
    run(100*ms)
    return len(M.t) / 100.0  # Return firing rate

# Simulation sweep
results = []
for factor in np.linspace(0.1, 0.9, 6):
    rate = run_adaptation_simulation(factor)
    results.append({"Stability_Factor": round(factor, 2), "Firing_Rate_Hz": round(rate, 2)})

# Display results table
df = pd.DataFrame(results)
print(df.to_string(index=False))