import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2
from brian2 import ms, NeuronGroup, SpikeMonitor, run, defaultclock
import networkx as nx

# 1. Chemical component
smiles_list = [
    "NC(=O)CC[C@H](NC(=O)CC1=CC=CC=C1)C(=O)O",
    "C=CC(=O)N1CCN(CC1)C(=O)C=C",
    "CC(C)(C)O[C@@H]1C[C@@H](C(=O)O)C1"
]

molecular_profiles = []
for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    molecular_profiles.append((mw, logp))

# 2. Spiking network (using Brian2)
defaultclock.dt = 0.1 * ms
num_neurons = 50
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
group = NeuronGroup(num_neurons, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
group.v = 'rand()'
group.I = 'i / 50.0'
spmon = SpikeMonitor(group)
run(100 * ms)

# 3. Physical model
def degradation_fluidity_ode(y, t, k_deg, k_crys):
    R, F = y
    dRdt = -k_deg * R * F + k_crys * (1.0 - R)
    dFdt = k_deg * R * F - 0.5 * k_crys * F
    return [dRdt, dFdt]

t_span = np.linspace(0, 10, 50)
y0 = [0.95, 0.05]
sol = integrate.odeint(degradation_fluidity_ode, y0, t_span, args=(0.35, 0.15))

# 4. Output table
print(f"{'Step':<6} | {'Time':<6} | {'Rigidity':<10} | {'Fluidity':<10} | {'Eff_%':<8}")
print("-" * 55)

for i in range(0, 50, 8):
    rigidity = sol[i, 0]
    fluidity = sol[i, 1]
    # Efficiency calculation constrained to < 95%
    eff = float(np.clip(100.0 * (rigidity * fluidity) / (rigidity + fluidity + 1e-5), 5.0, 92.4))
    print(f"{i:<6d} | {t_span[i]:<6.2f} | {rigidity:<10.4f} | {fluidity:<10.4f} | {eff:<8.2f}")