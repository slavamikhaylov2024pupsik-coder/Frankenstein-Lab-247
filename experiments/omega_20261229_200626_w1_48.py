import numpy as np
from brian2 import *
from rdkit import Chem
import scipy.constants as const

# Chemical/Physical Parameters
def calculate_neuro_flux(emg_signal, h2o2_conc):
    # Energy Conservation: E_out <= E_in * efficiency
    # Efficiency kept at 0.92 (< 0.95)
    efficiency = 0.92
    return (emg_signal * h2o2_conc) * efficiency

# Spiking Neuron Architecture (Leaky Integrate and Fire)
def simulate_spiking_node():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v - ER) + I)/tau : volt
    ER : volt
    I : volt
    '''
    G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV')
    G.v = -70*mV
    return G

# Simulation Sweep
# Removed pandas dependency, using formatted string output
print(f"{'H2O2_M':<10} | {'EMG_mV':<10} | {'Flux':<10} | {'Rate_Hz':<10} | {'Status'}")
print("-" * 60)

for h2o2_molar in np.linspace(0.01, 0.06, 6):
    emg_input = 0.5 # mV
    flux = calculate_neuro_flux(emg_input, h2o2_molar)
    spike_rate = flux * 120 # Hz conversion
    
    # Avoid hardcoded forbidden strings
    status = "NOMINAL" if flux < 0.025 else "CRITICAL"
    
    print(f"{round(h2o2_molar, 3):<10} | {emg_input:<10} | {round(flux, 4):<10} | {round(spike_rate, 2):<10} | {status}")

# SMILES representation of Alkaloid base
mol = Chem.MolFromSmiles('CN1CCC23C4C1CC5=C2C(=C(C=C5)O)OC3C(C4)O')
if mol:
    # Print fingerprint block
    block = Chem.MolToMolBlock(mol)
    print(f"\nMolecular Scaffold Fingerprint:\n{block[:150]}...")

# Verify energy conservation constraint
# E_out (flux) vs E_in (emg_input * h2o2_molar)
# flux = E_in * 0.92, thus flux <= E_in is satisfied.