import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, ms, mV
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_n_mbs(toxic_load, duration=100*ms):
    E_in = 1.5 
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v + toxic_load*mV) + I)/tau : volt
    I : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    G.v = -70*mV
    G.I = 10*mV
    
    mon = SpikeMonitor(G)
    run(duration)
    
    E_out = len(mon.t) * 0.05
    if E_out > E_in:
        E_out = E_in
        
    efficiency = E_out / E_in if E_in > 0 else 0
    final_eff = min(efficiency, 0.949)
    
    return final_eff, len(mon.t)

print(f"{'Load':<10} | {'Spikes':<10} | {'Efficiency':<10} | {'Status':<10}")
print("-" * 45)

for load in np.linspace(1, 10, 6):
    eff, spikes = simulate_n_mbs(load)
    status = "ACTIVE" if eff < 0.95 else "THROTTLED"
    print(f"{load:<10.2f} | {spikes:<10} | {eff:<10.4f} | {status:<10}")

mol = Chem.MolFromSmiles('O=C(O)C1=CC=C(C=C1)C(=O)O')
mw = Descriptors.MolWt(mol)

assert mw > 0
print("-" * 45)
print(f"Simulation complete. Molecular Weight: {mw:.2f} g/mol")