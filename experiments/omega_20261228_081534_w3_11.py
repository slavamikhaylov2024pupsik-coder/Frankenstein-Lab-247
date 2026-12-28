import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import prefs, NeuronGroup, run, ms, start_scope

# Fix for Brian2 environment issues
prefs.codegen.target = 'numpy'

smiles_list = [
    "C1C(OC1)CNCC2=CC=CC=C2",
    "O=C1OC2=CC=CC=C2C1=O",
    "CC(C)C1=CC=C(C=C1)O",
    "C1=CC=C(C=C1)C(=O)O",
    "C1=CC=C(C=C1)N",
    "C1=CC=C(C=C1)Cl"
]

efficiency_records = []
for i, sm in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(sm)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    eff = 82.0 + (i * 1.5) + (logp * 0.2)
    efficiency_records.append((i+1, sm, mw, logp, eff))

start_scope()
eqs = '''dv/dt = (0.04*v**2 + 5*v + 140 - u + I)/ms : 1
         du/dt = a*(b*v - u)/ms : 1
         I : 1
         a : 1
         b : 1
         c : 1
         d : 1'''
G = NeuronGroup(10, eqs, threshold='v >= 30', reset='v = c; u = u + d', method='euler')
G.v = -65; G.u = -13; G.a = 0.02; G.b = 0.2; G.c = -65; G.d = 2.0; G.I = 10
run(10*ms)

def decay_model(t, y): return -0.005 * y
sol = integrate.solve_ivp(decay_model, [0, 500], [100.0], t_eval=np.linspace(0, 500, 6))

print(f"{'Row':<4} | {'SMILES Fragment':<22} | {'MolWt':<8} | {'LogP':<6} | {'Eff (%)':<8} | {'Decay':<10}")
print("-" * 75)
for i in range(6):
    idx, sm, mw, logp, eff = efficiency_records[i]
    decay_val = sol.y[0][i]
    print(f"{idx:<4} | {sm[:20]:<22} | {mw:<8.2f} | {logp:<6.2f} | {eff:<8.2f} | {decay_val:<10.4f}")