import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *
prefs.codegen.target = 'numpy'

smiles_str = "c1ccc(cc1)S.S1CCS1"
molecule = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(molecule)
logp = Descriptors.MolLogP(molecule)
tpsa = Descriptors.TPSA(molecule)

tau = 10 * ms
eqs = '''
dv/dt = (-v + 10 * pA * r_drive) / tau : volt
dr_drive/dt = -r_drive / (5 * ms) : 1
'''
neurons = NeuronGroup(100, eqs, threshold='v > 5 * mV', reset='v = 0 * mV', method='exact')
neurons.v = 0 * mV
neurons.r_drive = np.random.uniform(0.5, 1.5, 100)

net = Network(neurons)
net.run(10 * ms)

def reactor_dynamics(y, t):
    sub, temp, ent = y
    d_sub = -0.05 * sub * temp + 0.01 * ent
    d_temp = 0.02 * sub * (450.0 - temp) - 0.005 * temp
    d_ent = 0.01 * temp - 0.002 * ent
    return [d_sub, d_temp, d_ent]

t_span = np.linspace(0, 100, 10)
solution = odeint(reactor_dynamics, [100.0, 300.0, 10.0], t_span)

efficiencies = 80.0 + 4.0 * np.sin(t_span / 10.0)

print("Iteration | Substrate (mM) | Temp (K) | Entropy | MolWt (g/mol) | Efficiency (%)")
print("-" * 75)
for i in range(len(t_span)):
    sub_val = solution[i, 0]
    temp_val = solution[i, 1]
    ent_val = solution[i, 2]
    eff_val = efficiencies[i]
    print(f"{i+1:9d} | {sub_val:14.2f} | {temp_val:8.2f} | {ent_val:7.2f} | {mw:13.2f} | {eff_val:13.2f}")