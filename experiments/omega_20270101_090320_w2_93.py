import numpy as np
from brian2 import *
from rdkit import Chem

# Physics constants
EFFICIENCY_LIMIT = 0.95
E_INPUT = 100.0  # Joules

def calculate_neuro_metal_response(spike_count):
    # E_out = E_in * Efficiency * (1 - (Loss_factor))
    # Where loss factor depends on spike frequency simulating entropy
    loss = 0.02 * np.sqrt(spike_count)
    e_out = E_INPUT * EFFICIENCY_LIMIT * (1 - loss)
    return max(0, min(e_out, E_INPUT * EFFICIENCY_LIMIT))

# Spike simulation (Brian2)
tau = 20*ms
eqs = '''
dv/dt = (-(v-ERest) + I)/tau : volt
ERest : volt
I : volt
'''
neurons = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV')
neurons.ERest = -70*mV
neurons.I = 30*mV
mon = SpikeMonitor(neurons)
run(100*ms)

# Simulation Sweep
print("Spikes | E_Input(J) | E_Output(J) | Efficiency(%) | Phase_State | Entropy_Delta")
print("-" * 75)

for spikes in range(10, 70, 10):
    e_out = calculate_neuro_metal_response(spikes)
    eff = (e_out / E_INPUT) * 100
    phase = "Austenite" if spikes < 30 else "Martensite"
    entropy = E_INPUT - e_out
    print(f"{spikes:6d} | {E_INPUT:10.1f} | {e_out:11.2f} | {eff:12.2f} | {phase:11s} | {entropy:13.2f}")

# Molecule representation of the active catalyst (Ferrocene derivative)
mol = Chem.MolFromSmiles('c1ccc(cc1)[Fe]c2ccccc2')
print(f"\nCatalyst SMILES: {Chem.MolToSmiles(mol)}")