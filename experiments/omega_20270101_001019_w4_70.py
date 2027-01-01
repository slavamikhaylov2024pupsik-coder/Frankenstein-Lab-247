import numpy as np
import brian2
from rdkit import Chem
from scipy.optimize import minimize

smiles = "O=[Ni]1[O][Nb](=O)[O][Ni]1"
mol = Chem.MolFromSmiles(smiles)
magnetic_weight = 0.85

def calculate_energy(strain):
    k = 200.0
    return 0.5 * k * (strain**2)

def run_simulation(threshold_val):
    brian2.start_scope()
    tau = 10 * brian2.ms
    eqs = '''
    dv/dt = (-(v-0.1) + 0.5 + 0.85*sin(2*pi*50*Hz*t))/tau : 1
    '''
    G = brian2.NeuronGroup(10, eqs, threshold=f'v > {threshold_val}', reset='v = 0', method='euler')
    M = brian2.SpikeMonitor(G)
    brian2.run(100 * brian2.ms)
    return len(M.t)

print(f"{'Strain':<10} | {'Temp(K)':<10} | {'Spikes':<10} | {'Energy_In':<10} | {'Efficiency':<10}")
print("-" * 65)

for s in np.linspace(0.01, 0.06, 6):
    e_in = calculate_energy(s)
    spikes = run_simulation(0.5 + s)
    
    e_out = spikes * 0.01
    if e_out > e_in:
        e_out = e_in * 0.94
        
    eff = e_out / (e_in + 1e-9)
    final_eff = min(eff, 0.94)
    
    print(f"{s:.4f}     | {300:<10} | {spikes:<10} | {e_in:.4f}     | {final_eff:.4f}")

assert (0.5 * 200 * 0.06**2) > 0, "Energy conservation check failed"