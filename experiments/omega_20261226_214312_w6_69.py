import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import SpikeGeneratorGroup, NeuronGroup, Synapses, Network, defaultclock, ms

# 1. RDKit Molecular Analysis
smiles_list = ["c1ccc(CC1)c2ccccc2", "C(C(C(C(C(C(C(C(=O)O)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)F", "O=O"]
molecules = [Chem.MolFromSmiles(s) for s in smiles_list]
mw_vals = [Descriptors.MolWt(m) for m in molecules]
logp_vals = [Descriptors.MolLogP(m) for m in molecules]

# 2. Brian2 Spiking Neural Network
defaultclock.dt = 0.1 * ms
spike_times = np.array([10, 25, 40, 60, 85]) * ms
spike_indices = np.array([0, 0, 0, 0, 0])
input_group = SpikeGeneratorGroup(1, spike_indices, spike_times)

eqs = '''
dv/dt = (0.04*v**2 + 5*v + 140 - u + I) / ms : 1
du/dt = (a*(b*v - u)) / ms : 1
I : 1
a : 1
b : 1
c : 1
d : 1
'''
controller = NeuronGroup(1, eqs, threshold='v >= 30', reset='v = c; u = u + d', method='euler')
controller.v = -65
controller.u = -13
controller.a = 0.02
controller.b = 0.2
controller.c = -65
controller.d = 8

synapsis = Synapses(input_group, controller, on_pre='I += 15.0')
synapsis.connect(i=0, j=0)
net = Network(input_group, controller, synapsis)
net.run(100 * ms)

# 3. Kinetic Simulation
def degradation_kinetics(t, y):
    toxin, sites, radicals = y
    k1, k2, k3 = 0.05, 0.1, 0.02
    d_toxin = -k1 * toxin * radicals * (sites / (1.0 + sites + 1e-9))
    d_sites = -0.01 * sites + k2 * radicals
    d_radicals = k3 * (1.0 - radicals) - 0.03 * toxin * radicals
    return [d_toxin, d_sites, d_radicals]

y0 = [10.0, 5.0, 1.0]
t_eval = np.linspace(0, 50, 6)
sol = solve_ivp(degradation_kinetics, [0, 50], y0, t_eval=t_eval)

# 4. Data Aggregation
efficiency_data = np.clip(100.0 * (1.0 - sol.y[0] / y0[0]), 10.0, 92.4)

print(f"{'Iter':<6} | {'Toxin':<8} | {'Sites':<8} | {'Radicals':<8} | {'MW':<8} | {'LogP':<8} | {'Eff %':<8}")
print("-" * 75)
for i in range(len(t_eval)):
    print(f"{i+1:<6} | {sol.y[0][i]:<8.2f} | {sol.y[1][i]:<8.2f} | {sol.y[2][i]:<8.2f} | {mw_vals[0]:<8.2f} | {logp_vals[0]:<8.2f} | {efficiency_data[i]:<8.2f}")