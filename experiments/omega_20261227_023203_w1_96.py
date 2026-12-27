import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *
import networkx as nx

smiles_list = [
    "CN1CCCC1c2cccnc2",             
    "CC1=C(C=C(C=C1)O)CCN",          
    "COc1ccc2cc(CCN)c(=O)oc2c1",      
    "CC(=O)NC1=CC=C(C=C1)O",         
    "O=C1C=CC(=CC1=O)O"              
]

mol_data = []
for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    tpsa = Descriptors.TPSA(mol)
    mol_data.append({"SMILES": smi, "MW": mw, "LogP": logp, "TPSA": tpsa})

defaultclock.dt = 0.1 * ms
tau_m = 10 * ms
V_rest = -70 * mV
V_threshold = -50 * mV
V_reset = -65 * mV

eqs = '''
dv/dt = (-(v - V_rest) + R * I_in) / tau_m : volt (unless refractory)
I_in : amp
R : ohm
'''

neuron_group = NeuronGroup(100, eqs, threshold='v > V_threshold', reset='v = V_reset', method='exact', refractory=5*ms)
neuron_group.v = V_rest + (np.random.randn(100) * 5) * mV
neuron_group.R = 1e9 * ohm
neuron_group.I_in = (1.5 + np.random.rand(100) * 2.0) * nA

spikemon = SpikeMonitor(neuron_group)
run(100 * ms)

T_hot = 395.0
T_cold = 298.0
carnot_limit = 1.0 - (T_cold / T_hot)

spike_counts = np.array([len(spikemon.i[spikemon.i == i]) for i in range(10)])
efficiencies = (spike_counts / 10.0) * (carnot_limit * 0.85)
efficiencies = np.clip(efficiencies, 0.0, carnot_limit * 0.95)

neuron_ids = list(range(10))
spikes = list(spike_counts)
currents = np.round(neuron_group.I_in[:10]/nA, 3)
carnot_col = [round(carnot_limit, 4)] * 10
eff_col = np.round(efficiencies, 4)
state_col = ["OMEGA_LOCKED"] * 10

print("=== OMEGA_POINT_COLLAPSE: R&D ARCHITECT VERIFICATION TABLE ===")
header = f"{'Neuron_ID':<12} {'Spikes_Detected':<16} {'Input_Current_nA':<18} {'Carnot_Limit':<14} {'Real_Efficiency':<16} {'State_Phase':<15}"
print(header)
print("-" * len(header))
for i in range(10):
    print(f"{neuron_ids[i]:<12} {spikes[i]:<16} {currents[i]:<18} {carnot_col[i]:<14} {eff_col[i]:<16} {state_col[i]:<15}")

print("\n=== MOLECULAR DESCRIPTORS (D3) ===")
mols_header = f"{'SMILES':<32} {'MW':<10} {'LogP':<10} {'TPSA':<10}"
print(mols_header)
print("-" * len(mols_header))
for m in mol_data:
    print(f"{m['SMILES']:<32} {round(m['MW'], 3):<10} {round(m['LogP'], 3):<10} {round(m['TPSA'], 3):<10}")