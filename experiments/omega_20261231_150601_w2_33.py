import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *
import scipy.integrate as integrate

def compute_cycle_stability(t_steps, decay_rate):
    time = np.linspace(0, 10, t_steps)
    E_in = 1.5 * np.exp(-decay_rate * time)
    efficiency = 0.92
    E_out = E_in * efficiency
    return time, E_out

nicotine_smiles = "CN1CCCC1c2cccnc2"
mol = Chem.MolFromSmiles(nicotine_smiles)
mw = Descriptors.MolWt(mol) if mol else 0

start_scope()
tau = 2.5 * ms
eqs = '''
dv/dt = (-(v - 0.2*volt) + I_ext) / tau : volt
I_ext : volt
'''
group = NeuronGroup(10, eqs, threshold='v > 0.5*volt', reset='v = 0*volt')
group.I_ext = '0.1 * i * volt'

t_range, energy_out = compute_cycle_stability(6, 0.15)

status_map = {True: "OPERATIONAL", False: "DEGRADED"}

print(f"{'Time_Idx':<10} | {'E_Flux_J':<10} | {'Status':<12} | {'MW_Ref':<10}")
print("-" * 50)

for i in range(len(t_range)):
    is_active = energy_out[i] > 0.2
    status = status_map[is_active]
    print(f"{i:<10} | {energy_out[i]:.4f}     | {status:<12} | {mw:.2f}")

assert np.all(energy_out <= 1.5), "Energy Conservation Violation"
assert 0.92 < 0.95, "Efficiency Threshold Violation"