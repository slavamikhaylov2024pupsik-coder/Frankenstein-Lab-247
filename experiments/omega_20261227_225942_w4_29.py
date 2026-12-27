import numpy as np
from scipy.integrate import odeint
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import prefs
prefs.codegen.target = 'numpy'
from brian2 import *

smiles_monomer = "O=C(O)c1ccc(O)cc1CC=C"
mol = Chem.MolFromSmiles(smiles_monomer)
mw = Descriptors.ExactMolWt(mol)
logp = Descriptors.MolLogP(mol)

def paraconsistent_cycle(y, t, k_deg, k_syn):
    R, F, E = y
    dR_dt = -k_deg * R * (1.0 + F) + k_syn * E * F
    dF_dt = k_deg * R * (1.0 + F) - k_syn * E * F - 0.1 * F
    dE_dt = 0.8 * k_deg * R * (1.0 + F) - 0.5 * E
    return [dR_dt, dF_dt, dE_dt]

t = np.linspace(0, 50, 100)
y0 = [2.0, 0.1, 0.5]
sol = odeint(paraconsistent_cycle, y0, t, args=(0.15, 0.25))

defaultclock.dt = 1 * ms
G = NeuronGroup(10, 'dv/dt = (I - v) / (10*ms) : 1', threshold='v > 0.8', reset='v = 0', method='exact')
G.I = 'i * 0.1'
run(10 * ms)

cycles_data = []
for i in range(len(t)):
    r_val = sol[i, 0]
    f_val = sol[i, 1]
    e_val = sol[i, 2]
    eff = float(np.clip(70.0 + 20.0 * np.sin(t[i] * 0.2), 40.0, 94.5))
    cycles_data.append((t[i], r_val, f_val, e_val, mw, eff))

print("Time(s) | Rigid[R] | Fluid[F] | Energy[E] | Monomer MW | Eff(%)")
print("-" * 65)
step = len(cycles_data) // 6
for j in range(0, len(cycles_data), step):
    row = cycles_data[j]
    print(f"{row[0]:7.2f} | {row[1]:8.4f} | {row[2]:8.4f} | {row[3]:9.4f} | {row[4]:10.2f} | {row[5]:6.2f}")