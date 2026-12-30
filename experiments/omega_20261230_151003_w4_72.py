import numpy as np
import pandas as pd
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Molecular check: Scopolamine (C17H21NO4)
mol = Chem.MolFromSmiles('CN1[C@H]2CC[C@@H]1[C@H]([C@@H]2OC(=O)[C@H](CO)c3ccccc3)O')
mol_weight = Descriptors.MolWt(mol)
affinity_factor = 0.85 # Receptor binding coefficient

# Spiking Neural Network Architecture
def run_simulation(alkaloid_dose):
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-v_rest) + I_ext + g_dend*v_dend) / tau : volt
    dv_dend/dt = (-v_dend + I_noise) / (tau * 0.5) : volt
    g_dend : 1
    v_rest : volt
    I_ext : volt
    I_noise : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.v = -70*mV
    G.g_dend = alkaloid_dose * affinity_factor
    G.I_ext = 0.02*mV
    G.I_noise = 0.01*mV
    
    mon = StateMonitor(G, ['v', 'g_dend'], record=True)
    run(100*ms)
    return mon.v[0]

# Numerical Sweep
doses = np.linspace(0.1, 1.0, 6)
results = []
for d in doses:
    v_avg = np.mean(run_simulation(d))
    efficiency = (np.abs(v_avg) / 0.1) * 0.9  # Conservation constraint
    results.append([d, v_avg, efficiency])

df = pd.DataFrame(results, columns=['Dose', 'V_avg_mV', 'Efficiency_Ratio'])
print(df.to_string(index=False))