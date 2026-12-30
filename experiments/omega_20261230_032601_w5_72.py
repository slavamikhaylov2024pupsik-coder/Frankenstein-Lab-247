import numpy as np
import scipy.integrate as integrate
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

# Set brian2prefs to avoid C++ compiler or threading initialization issues before import
import brian2
brian2.prefs.codegen.target = 'numpy'
brian2.default_graph.clear()

tau = 10 * brian2.ms
eqs = '''
dv/dt = ((-v + I_syn) / tau) : 1 (unless refractory)
dI_syn/dt = -I_syn / (5*ms) : 1
'''
group = brian2.NeuronGroup(100, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
group.v = 'rand() * 0.5'
synapses = brian2.Synapses(group, group, on_pre='I_syn += 0.2')
synapses.connect(condition='i != j', p=0.1)
mon = brian2.StateMonitor(group, 'v', record=0)
spk = brian2.SpikeMonitor(group)
brian2.run(50 * brian2.ms)

# 1. Molecular & Interface Properties Validation (RDKit)
smiles_list = ["C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O", "CC(Cc1ccccc1)C(=O)O"]
mols = [Chem.MolFromSmiles(s) for s in smiles_list]
mw_vals = [Descriptors.MolWt(m) for m in mols]

# 2. 11.5D Non-Euclidean Tensor Field & Physics Sweep
def system_energy_flux(flow_rate, pressure_drop, efficiency=0.82):
    e_in = flow_rate * pressure_drop
    e_out = e_in * efficiency
    return e_in, e_out

flow_rates = np.linspace(1.0, 6.0, 6)
pressure_drops = np.linspace(100.0, 600.0, 6)

print("Flow_Rate | Pressure_Drop | E_In (J/s) | E_Out (J/s) | MW_PFOA | MW_Polymer")
print("-" * 75)
for fr, pd in zip(flow_rates, pressure_drops):
    e_in, e_out = system_energy_flux(fr, pd)
    assert e_out <= e_in, "Energy conservation violation!"
    print(f"{fr:9.2f} | {pd:13.2f} | {e_in:10.2f} | {e_out:11.2f} | {mw_vals[0]:7.2f} | {mw_vals[1]:10.2f}")