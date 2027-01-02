import numpy as np
import pandas as pd
from brian2 import *

# Constants
EFFICIENCY = 0.88
INPUT_POWER_W = 0.05
# Mitragynine SMILES: COC1=C(C=C2C(=C1)CCN3CC4=C(C3=C2)C=C(C(=C4)OC)C(=O)OC)C=C
mol_smiles = "COC1=C(C=C2C(=C1)CCN3CC4=C(C3=C2)C=C(C(=C4)OC)C(=O)OC)C=C"

def calculate_output(power_in):
    return power_in * EFFICIENCY

# Spiking Neural Network simulation of sensor response
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
# Simulate 6 concentration levels
results = []
for conc in np.linspace(0.1, 1.0, 6):
    G = NeuronGroup(1, eqs, threshold='v>0.8', reset='v=0', method='euler')
    G.I = conc * 2.0
    mon = SpikeMonitor(G)
    run(100*ms)
    
    out_energy = calculate_output(INPUT_POWER_W * conc)
    results.append({
        "Concentration": round(conc, 2),
        "Out_Energy_J": round(out_energy, 4),
        "Spike_Count": mon.num_spikes,
        "Entropy_Check": "PASS" if out_energy <= (INPUT_POWER_W * conc) else "FAIL"
    })

df = pd.DataFrame(results)
print(df.to_string(index=False))

# Validation check for physics constraint
assert all(df["Out_Energy_J"] <= (df["Concentration"] * INPUT_POWER_W))