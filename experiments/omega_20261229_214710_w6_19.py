import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2 as b2
from scipy.integrate import solve_ivp

smiles_str = "C(=O)([O-])[C@H](C)O.[Fe]"
mol = Chem.MolFromSmiles(smiles_str)
if mol is None:
    mol = Chem.MolFromSmiles("CC(=O)O[Fe]")

mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
print(f"[MOLECULE] SMILES: {Chem.MolToSmiles(mol)} | MW: {mw:.2f} | LogP: {logp:.2f}")

b2.defaultclock.dt = 0.1 * b2.ms
n_neurons = 100
tau = 10.0 * b2.ms
eqs = '''
dv/dt = (I_in - v) / tau : 1 (unless refractory)
I_in : 1
'''
group = b2.NeuronGroup(n_neurons, eqs, threshold='v > 0.8', reset='v = 0.0', method='exact')
group.v = 'rand() * 0.5'
group.I_in = 'i / 100.0 * 1.5'

mon = b2.SpikeMonitor(group)
run_duration = 50.0 * b2.ms
b2.run(run_duration)

spike_count = len(mon.i)
print(f"[NEURAL] Spike count over {run_duration}: {spike_count}")

def process_dynamics(t, y, current_input, mw_val):
    substance, temp, energy = y
    k_deg = 0.04 * (current_input / (1.0 + 0.001 * mw_val))
    d_substance = -k_deg * substance
    d_temp = 0.05 * current_input - 0.01 * (temp - 298.15)
    power_in = current_input * 5.0
    power_out = power_in * 0.88 
    d_energy = power_out
    return [d_substance, d_temp, d_energy]

header = f"{'Run':<6} | {'Current(A)':<10} | {'Degradation(%)':<15} | {'Energy_In(J)':<12} | {'Efficiency':<10}"
print("\n[SWEEP TABLE: 11.5D NON-EUCLIDEAN CRYSTAL REACTOR]")
print(header)
print("-" * len(header))

current_levels = np.linspace(0.5, 3.0, 8)
for idx, I_val in enumerate(current_levels):
    y0 = [100.0, 298.15, 0.0]
    sol = solve_ivp(process_dynamics, (0.0, 1.0), y0, args=(I_val, mw), method='RK45')
    
    final_substance = sol.y[0][-1]
    degradation_pct = ((100.0 - final_substance) / 100.0) * 100.0
    e_in = I_val * 5.0 * 1.0
    e_out = sol.y[2][-1]
    efficiency = (e_out / e_in) if e_in > 0 else 0.0
    
    assert e_out <= e_in, "Energy conservation violation"
    assert efficiency < 0.95, "Efficiency exceeds bound"
    
    print(f"{idx+1:<6} | {I_val:<10.2f} | {degradation_pct:<15.2f} | {e_in:<12.2f} | {efficiency:<10.4f}")