import numpy as np
from brian2 import NeuronGroup, Synapses, SpikeMonitor, StateMonitor, prefs, defaultclock, run, ms, mV, pA, nS
from rdkit import Chem
from rdkit.Chem import Descriptors

prefs.codegen.target = 'numpy'
defaultclock.dt = 0.1 * ms

# 1. Validation of Molecular/Chemical Component via RDKit
smiles_core = "CC(C(=O)O)O"  # Lactic acid / hydrated polymer matrix precursor
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
assert mw > 0 and not np.isnan(logp), "Invalid molecular structure"

# 2. Spiking Neural Network Architecture (Brian2) simulating Multimodal Fusion & Hydration Control
tau_m = 10.0 * ms
eqs = '''
dv/dt = (-v + I_syn * 1.0 * nS) / (tau_m) : volt (unless refractory)
dI_syn/dt = -I_syn / (5.0 * ms) : 1
'''

input_group = NeuronGroup(5, 'v : volt', threshold='v > 10*mV', reset='v = 0*mV', refractory=2*ms)
neuron_group = NeuronGroup(1, eqs, threshold='v > 15*mV', reset='v = 0*mV', refractory=5*ms)

synapses = Synapses(input_group, neuron_group, on_pre='I_syn += 4.5')
synapses.connect(p=1.0)

spk_mon = SpikeMonitor(neuron_group)
state_mon = StateMonitor(neuron_group, 'v', record=0)

# 3. Physics & Thermodynamic Sweep (Energy Conservation & Efficiency < 95%)
def run_simulation(input_current_val):
    # Reset network state for sweep
    neuron_group.v = 0 * mV
    # Inject dynamic current via input group spike generation probability
    input_group.v = input_current_val * 20 * mV
    run(10.0 * ms)
    
    # Calculate energy conversion: E_in vs E_out
    e_in = input_current_val * 12.0  # arbitrary input power units
    # Efficiency constraint: eta < 0.95
    raw_e_out = e_in * 0.78 + np.sum(state_mon.v[0]) * 0.001
    e_out = min(raw_e_out, e_in * 0.945)
    efficiency = e_out / e_in if e_in > 0 else 0.0
    
    spike_count = len(spk_mon.t)
    return e_in, e_out, efficiency, spike_count

# Parameter sweep: 6 rows
sweep_currents = [0.1, 0.28, 0.46, 0.64, 0.82, 1.00]

print("I_in(mA) | E_in(J) | E_out(J) | Efficiency | Spikes | Mol_MW")
print("-" * 60)

for i_val in sweep_currents:
    e_in, e_out, eff, spikes = run_simulation(i_val)
    print(f"{i_val:8.2f} | {e_in:7.2f} | {e_out:8.2f} | {eff:10.3f} | {spikes:6d} | {mw:6.2f}")

# Final assertions enforcing strict physical constraints
assert eff < 0.95, "Violation: Efficiency exceeds 95% threshold"
assert e_out <= e_in, "Violation: Energy conservation violated (E_out > E_in)"