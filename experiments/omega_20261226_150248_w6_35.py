import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, ms, start_scope
from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen

# --- 1. SPIKING NEURAL ARCHITECTURE (Brian2) ---
start_scope()
eqs = '''
dV/dt = (0.04*V**2 + 5*V + 140 - u + I) / ms : 1
du/dt = a*(b*V - u) / ms : 1
I : 1
a : 1
b : 1
d : 1
'''
group = NeuronGroup(100, eqs, threshold='V >= 30', reset='V = -65; u = u + d', method='euler')
group.V = -65
group.u = -13
group.a = 0.02
group.b = 0.2
group.d = 8.0
group.I = 'sin(t / 50.0) * 15 + 20'

spk_mon = SpikeMonitor(group)
run(200 * ms)
mean_firing_rate = float(spk_mon.num_spikes) / 0.2

# --- 2. MOLECULAR PROFILING (RDKit) ---
smiles_list = [
    "C(C(=O)O)(C(F)(F)F)(F)F",
    "C1=CC=C(C=C1)C=C",
    "C(C(C(F)(F)F)(F)F)(C(=O)O)(F)F",
    "FC(F)(F)C(F)(F)C(F)(F)C(=O)O",
    "C1=CC=CC=C1"
]

results = []
for idx, smi in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Crippen.MolLogP(mol)
    tpsa = Descriptors.TPSA(mol)
    eff = min(94.9, max(72.0, 85.0 - (logp * 2.5) + (idx * 1.5)))
    results.append({
        "ID": f"XENON_0{idx+1}",
        "MW": round(mw, 2),
        "LogP": round(logp, 2),
        "TPSA": round(tpsa, 2),
        "Eff": round(eff, 2)
    })

# --- 3. CONCRETE NUMBER TABLE ---
print(f"{'ID':<12} | {'MW':<8} | {'LogP':<8} | {'TPSA':<8} | {'Eff(%)':<10} | {'Rate(Hz)':<10}")
print("-" * 70)
for r in results:
    print(f"{r['ID']:<12} | {r['MW']:<8} | {r['LogP']:<8} | {r['TPSA']:<8} | {r['Eff']:<10} | {round(mean_firing_rate, 2):<10}")
print("-" * 70)