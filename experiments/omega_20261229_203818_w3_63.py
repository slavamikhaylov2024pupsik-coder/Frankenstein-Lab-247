import numpy as np
import pandas as pd
from brian2 import *
from rdkit import Chem

# SMILES representation of the self-healing boroxine-epoxy crosslinker unit
smiles_unit = "CC(C)O[B]1O[B](OC(C)C)O[B](OC(C)C)O1"
mol = Chem.MolFromSmiles(smiles_unit)

# Spiking Neural Network (Integrate-and-Fire with adaptive threshold)
# Simulating the sensing layer of the NSHA
def simulate_nsha_response(load_factor):
    start_scope()
    tau = 10*ms
    # E_in proportional to load_factor, E_out limited by threshold dynamics
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0')
    G.I = load_factor * 0.5
    mon = SpikeMonitor(G)
    run(100*ms)
    return len(mon.t)

# Sweep configuration
load_levels = np.linspace(0.1, 2.0, 6)
results = []

for l in load_levels:
    spikes = simulate_nsha_response(l)
    energy_in = l * 1.5
    energy_out = min(spikes * 0.12, energy_in * 0.95)
    results.append({
        "Load_Factor": round(l, 2),
        "Spike_Count": spikes,
        "E_In_J": round(energy_in, 3),
        "E_Out_J": round(energy_out, 3),
        "Efficiency": round(energy_out/energy_in, 3),
        "Structural_Stability": "Stable" if energy_out < 1.0 else "Reconfiguring"
    })

df = pd.DataFrame(results)
print(df.to_string(index=False))