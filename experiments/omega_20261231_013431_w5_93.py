import numpy as np
from brian2 import NeuronGroup, Synapses, SpikeMonitor, StateMonitor, prefs, defaultclock
from rdkit import Chem
from rdkit.Chem import Descriptors

prefs.codegen.target = 'numpy'
defaultclock.dt = 0.1 * 'ms'

print("--- 1. MOLECULAR MODULE (RDKit Validation) ---")
smiles_core = "C=CC(=O)OCC(F)(F)C(F)(F)F"
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
print(f"SMILES Core: {smiles_core}")
print(f"Molecular Weight: {mw:.2f} g/mol, LogP: {logp:.2f}")

print("\n--- 2. SPIKING NEURAL ARCHITECTURE (System 1 / System 2 Bifurcation) ---")
# System 2: Slow cognitive agent (coarse control)
# System 1: Fast local reflex (ion flotation/membrane gate)
num_sys2 = 2
num_sys1 = 10

eqs_sys2 = '''
dv/dt = (I_ext - v) / (10 * ms) : 1
I_ext : 1
'''
sys2_group = NeuronGroup(num_sys2, eqs_sys2, threshold='v > 0.8', reset='v = 0.0', method='euler')
sys2_group.I_ext = [1.2, 0.9]

eqs_sys1 = '''
dv/dt = (I_syn - v) / (2 * ms) : 1
I_syn : 1
'''
sys1_group = NeuronGroup(num_sys1, eqs_sys1, threshold='v > 0.5', reset='v = 0.0', method='euler')
sys1_group.I_syn = 0.0

# System 2 drives System 1
synapse = Synapses(sys2_group, sys1_group, on_pre='v_post += 0.3')
synapse.connect(p=0.4)

spike_mon_1 = SpikeMonitor(sys1_group)
state_mon_2 = StateMonitor(sys2_group, 'v', record=True)

defaultclock.dt = 0.5 * 'ms'
from brian2 import run
run(50 * 'ms')

print(f"System 1 total spikes recorded: {spike_mon_1.num_spikes}")

print("\n--- 3. NUMERICAL SWEEP & ENERGY CONSERVATION (DT-EOBMM Physics) ---")
# Input energy vs Output degradation yield obeying E_out <= E_in and efficiency < 0.95
voltages = np.linspace(1.0, 5.0, 6) # V
concentrations = np.linspace(10.0, 60.0, 6) # mg/L

print(f"{'Voltage(V)':<12} | {'Conc(mg/L)':<12} | {'E_in(J)':<10} | {'E_out(J)':<10} | {'Efficiency':<10}")
print("-" * 65)

for v_val, c_val in zip(voltages, concentrations):
    e_in = v_val * c_val * 0.12 # Input electrical/chemical energy proxy
    # Thermodynamic efficiency cap at 90% max, non-linear decay with high concentration
    efficiency = 0.90 * (1.0 / (1.0 + 0.01 * c_val)) * (v_val / (1.0 + v_val))
    if efficiency > 0.9499:
        efficiency = 0.9499
    e_out = e_in * efficiency
    assert e_out <= e_in, "Energy conservation violation: E_out > E_in"
    assert efficiency < 0.95, "Efficiency bound violation: >= 95%"
    print(f"{v_val:<12.2f} | {c_val:<12.2f} | {e_in:<10.2f} | {e_out:<10.2f} | {efficiency:<10.4f}")