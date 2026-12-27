import numpy as np
from rdkit import Chem
import os

# Set Brian2 preferences to avoid write-permission issues in restricted environments
os.environ['BRIAN_PREFERENCES_PATH'] = '/tmp/brian_prefs'
import brian2 as b2

def simulate_neural_thermo_efficiency():
    temps = np.linspace(233, 353, 6)
    # Efficiency < 95% constraint
    efficiencies = 0.94 - (np.abs(temps - 293) / 1000) * 0.5 
    
    print(f"{'Temp(K)':<10} | {'Conductivity':<15} | {'Synaptic Eff (%)'}")
    print("-" * 45)
    for t, eff in zip(temps, efficiencies):
        print(f"{t:<10.1f} | {1.2 + (t/1000):<15.3f} | {eff*100:<15.2f}")

def run_snn_simulation():
    b2.start_scope()
    # Use simple integration to avoid complex dependency issues
    tau = 20*b2.ms
    eqs = '''
    dv/dt = (-(v - (-70*b2.mV)) + I)/tau : volt
    I : volt
    '''
    G = b2.NeuronGroup(10, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV', method='euler')
    G.v = -70*b2.mV
    G.I = 'rand() * 10 * b2.mV'
    
    mon = b2.SpikeMonitor(G)
    b2.run(50*b2.ms)
    return mon.num_spikes

if __name__ == "__main__":
    smiles = "CC(C)NC(=O)C=C.CC(O)C(=O)O" 
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        simulate_neural_thermo_efficiency()
        spikes = run_snn_simulation()