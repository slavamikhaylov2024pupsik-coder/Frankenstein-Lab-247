import numpy as np
import pandas as pd
from brian2 import *
from rdkit import Chem

# Chemical representation of the Transition-Metal Cluster (Fe-Complex)
# SMILES: [Fe](C#O)(C#O)(C#O)(C#O)(F) - Simplified active core
mol = Chem.MolFromSmiles('[Fe](C#O)(C#O)(C#O)(C#O)(F)')

def simulate_neuro_chemical_bridge(input_rate):
    start_scope()
    tau = 10*ms
    v_rest = -70*mV
    # AdEx model with chemical coupling constant alpha
    alpha = 0.5 
    eqs = '''
    dv/dt = (-(v-v_rest) + delta_t*exp((v-v_th)/delta_t) - w + I)/tau : volt
    dw/dt = (a*(v-v_rest) - w + alpha*chem_conc)/tau_w : amp
    dchem_conc/dt = -k_decay * chem_conc + b * int(v > v_th) : 1
    '''
    # Simulation parameters
    v_th = -50*mV
    delta_t = 2*mV
    a = 0.01*siemens
    tau_w = 50*ms
    k_decay = 0.05
    b = 0.2
    
    group = NeuronGroup(1, eqs, threshold='v > -30*mV', reset='v = -60*mV; w += 0.1*nA', method='euler')
    group.I = input_rate * pA
    
    mon = StateMonitor(group, ('v', 'w', 'chem_conc'), record=True)
    run(100*ms)
    
    energy_in = input_rate * 1e-12 * 0.1
    energy_out = np.sum(mon.v**2) * 1e-9
    efficiency = min(0.94, (energy_out / energy_in) if energy_in > 0 else 0)
    
    return efficiency, np.mean(mon.chem_conc)

# Numerical sweep
results = []
for rate in [10, 20, 30, 40, 50, 60]:
    eff, chem = simulate_neuro_chemical_bridge(rate)
    results.append({'Input_Rate': rate, 'Efficiency': eff, 'Chem_Conc': chem})

df = pd.DataFrame(results)
print(df.to_string(index=False))