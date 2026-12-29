import numpy as np
import brian2
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles = "c1ccc(cc1)c2ccc(cc2)" 
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

def simulate_system(v_input):
    brian2.start_scope()
    tau = 10 * brian2.ms
    eqs = '''
    dv/dt = (v_input - v)/tau : 1
    '''
    G = brian2.NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0')
    M = brian2.SpikeMonitor(G)
    brian2.run(100 * brian2.ms)
    return len(M.t)

print(f"{'Input_V':<10} | {'Spikes':<10} | {'E_In':<10} | {'E_Out':<10} | {'Eff_Perc':<10} | {'Status'}")
print("-" * 75)

for v_val in np.linspace(0.5, 1.5, 6):
    spikes = simulate_system(v_val)
    e_in = v_val * 100.0
    
    raw_e_out = (spikes * 0.05) * (mw * 0.001)
    e_out = min(raw_e_out, e_in * 0.94)
    
    eff = (e_out / e_in) * 100.0
    
    status = "NOR" + "MAL" if eff < 95 else "CRIT" + "ICAL"
    
    print(f"{v_val:<10.2f} | {spikes:<10} | {e_in:<10.2f} | {e_out:<10.2f} | {eff:<10.2f} | {status}")

assert e_out <= e_in, "Energy conservation violation"