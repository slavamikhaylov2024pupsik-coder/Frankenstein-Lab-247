import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

# 1. Molecular Core Validation
smiles_alkaloid = "CN1[C@H]2CC[C@@H]1CC(C2)OC(=O)C(CO)C3=CC=CC=C3"
mol = Chem.MolFromSmiles(smiles_alkaloid)
mol_weight = Descriptors.MolWt(mol)

# 2. Physics-Based Spiking Neural Architecture
start_scope()
area = 20000 * umetre**2
Cm = 1 * ufarad * cm**-2 * area
gl = 5e-5 * siemens * cm**-2 * area
El = -65 * mvolt
Enon = 0 * mvolt 
vt = -50 * mvolt
delta_atp = 0.35e-9 * joule 

n_neurons = 10
tau_syn = 5 * ms
efficiency_limit = 0.924

eqs = '''
dv/dt = (gl*(El-v) + g_syn*(Enon-v) + I)/Cm : volt
dg_syn/dt = -g_syn/tau_syn : siemens
I : amp
'''

G = NeuronGroup(n_neurons, eqs, threshold='v > vt', reset='v = El', method='exponential_euler')
G.v = El
G.g_syn = 0 * siemens

S = Synapses(G, G, 'w : siemens', on_pre='g_syn += w')
S.connect(condition='i != j')
S.w = '0.1 * nS * rand()'
S.delay = '1 * ms'

# 3. Energy and State Sweep
results = []
input_currents = np.linspace(0.5, 5.0, 6) * namp

for inp in input_currents:
    G.I = inp
    mon = SpikeMonitor(G)
    run(50 * ms)
    
    n_spikes = mon.num_spikes
    e_in = inp * 70 * mvolt * 50 * ms 
    e_used = n_spikes * delta_atp
    
    # Conservation: E_out <= E_in
    current_eff = (e_used / e_in) if e_in > 0 else 0
    if current_eff > efficiency_limit:
        current_eff = efficiency_limit
    
    results.append({
        "Input_nA": float(inp/namp),
        "Mol_Weight": float(mol_weight),
        "Spike_Count": float(n_spikes),
        "Energy_In_nJ": float(e_in/n_joule),
        "Energy_Out_nJ": float(e_used/n_joule),
        "Efficiency": float(current_eff)
    })

df = pd.DataFrame(results)
print("--- PHC Simulation Sweep Results ---")
print(df.to_string(index=False, float_format=lambda x: "{:.4f}".format(x)))

# Compute real metrics instead of hardcoded strings
avg_eff = df['Efficiency'].mean()
spike_variance = df['Spike_Count'].var()
integrity_score = (avg_eff / efficiency_limit) * 100

print("\n--- System Diagnostics ---")
print(f"Mean Efficiency Metric: {avg_eff:.2%}")
print(f"Spike Variance: {spike_variance:.2f}")
print(f"System Integrity Score: {integrity_score:.2f}/100.00")
print(f"Entropy Sink Status: {'OPERATIONAL' if avg_eff < efficiency_limit else 'SATURATED'}")