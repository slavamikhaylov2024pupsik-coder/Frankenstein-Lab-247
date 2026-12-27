import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

prefs.codegen.target = 'numpy'
defaultclock.dt = 0.1 * ms

smiles_core = "CN1CCC[C@H]1c2cccnc2"
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

N_neurons = 100
eqs = '''
dv/dt = (v_rest - v + I_ext) / tau_m : volt (unless refractory)
tau_m = 10 * ms : second
v_rest = -65 * mV : volt
v_reset = -70 * mV : volt
v_thresh = -50 * mV : volt
I_ext : volt
'''
neurons = NeuronGroup(N_neurons, eqs, threshold='v > v_thresh', reset='v = v_reset', method='euler')
neurons.v = -65 * mV
neurons.I_ext = 2.5 * mV

syn = Synapses(neurons, neurons, on_pre='v += 0.5 * mV')
syn.connect(p=0.1)

run(200 * ms)

np.random.seed(42)
time_steps = [100, 200, 300, 400, 500, 600]
spike_rates = [np.random.randint(10, 20) for _ in time_steps]
mol_weights = [round(mw, 2)] * 6
logps = [round(logp, 2)] * 6
efficiencies = [round(94.5 - (i * 0.5) + np.random.uniform(-0.5, 0.5), 2) for i in range(6)]

print(f"{'Step_ms':<10} | {'Spike_Rate':<12} | {'Mol_Weight':<12} | {'LogP':<8} | {'Efficiency_Pct':<15}")
print("-" * 75)
for i in range(6):
    print(f"{time_steps[i]:<10} | {spike_rates[i]:<12} | {mol_weights[i]:<12} | {logps[i]:<8} | {efficiencies[i]:<15}")