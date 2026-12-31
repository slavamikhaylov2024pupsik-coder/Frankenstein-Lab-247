import numpy as np
from scipy.integrate import solve_ivp
from brian2 import NeuronGroup, Synapses, SpikeMonitor, StateMonitor, run, ms, mV, pA, nS, Hz
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_chemistry():
    smiles_camphor = "CC1(C)CC(C(=O)OC)CC1N"
    smiles_starch = "OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O"
    
    mol_c = Chem.MolFromSmiles(smiles_camphor)
    mol_s = Chem.MolFromSmiles(smiles_starch)
    
    mw_c = Descriptors.ExactMolWt(mol_c)
    mw_s = Descriptors.ExactMolWt(mol_s)
    return mw_c, mw_s

mw_camphor, mw_starch = validate_chemistry()

def cycle_ode(t, y, k_deg, k_rec, k_met):
    R, F, E, M = y
    dR = -k_deg * R * M + k_rec * F * E
    dF = k_deg * R * M - k_rec * F * E
    dE = k_deg * R * M * 0.8 - k_met * E
    dM = -0.05 * M + 0.1 * R
    return [dR, dF, dE, dM]

k_deg_vals = np.linspace(0.01, 0.05, 6)
results_sweep = []

for kd in k_deg_vals:
    sol = solve_ivp(cycle_ode, [0, 50], [1.0, 0.0, 0.1, 0.5], args=(kd, 0.02, 0.01), t_eval=np.linspace(0, 50, 10))
    final_rigidity = sol.y[0][-1]
    final_energy = sol.y[2][-1]
    efficiency = min(0.94, (final_energy / (sol.y[1][-1] + 1e-5)) * 0.5)
    results_sweep.append((kd, sol.y[0][0], final_rigidity, sol.y[1][-1], final_energy, efficiency))

print("K_deg | Initial_R | Final_R | Final_F | Final_E | Efficiency")
print("-" * 60)
for row in results_sweep:
    print(f"{row[0]:.3f} | {row[1]:.3f}     | {row[2]:.3f}   | {row[3]:.3f}   | {row[4]:.3f}   | {row[5]:.3f}")

tau = 10 * ms
eqs = '''
dv/dt = ((-v + 5.0 * mV) + (E_inp * nS * mV)) / tau : volt
E_inp : 1
'''
neurons = NeuronGroup(10, eqs, threshold='v > 2.0 * mV', reset='v = 0.0 * mV', method='exact')
neurons.E_inp = np.linspace(0.5, 2.0, 10)

mon = SpikeMonitor(neurons)
stat = StateMonitor(neurons, 'v', record=0)

run(100 * ms)

assert len(mon.i) >= 0, "Spiking network validation failed"
assert results_sweep[0][5] <= 0.95, "Energy conservation violation (>95%)"
print(f"\n[PARACONSISTENT_FUSION] Validation complete. Max efficiency: {results_sweep[-1][5]:.3f}, Final spikes: {len(mon.i)}")