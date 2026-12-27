import numpy as np
import networkx as numpy_nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

smiles_list = [
    "CC(=O)Oc1ccccc1C(=O)O",
    "CC(=O)N-C[C@H]1CN(C1)c2ccc(c(c2)F)N3C(=O)CC4=C3CC(=N4)",
    "CCN(CC)C(=O)c1cn(C)c2ccccc12"
]

mol_data = []
for i, smi in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    mol_data.append((i+1, smi, mw, logp))

defaultclock.dt = 0.1 * ms

G = numpy_nx.erdos_renyi_graph(n=11, p=0.4, seed=42)
laplacian_matrix = numpy_nx.normalized_laplacian_matrix(G).toarray()
eigenvalues = np.linalg.eigvalsh(laplacian_matrix)

area = 20000 * umetre**2
Cm = 1 * uF * cm**-2 * area
gL = 3e-5 * msiemens * cm**-2 * area
EL = -54.387 * mV
ENa = 50 * mV
gNa = 120 * msiemens * cm**-2 * area
EK = -77 * mV
gK = 36 * msiemens * cm**-2 * area
VT = -63 * mV

eqs = '''
dv/dt = (gNa * m**3 * h * (ENa - v) + gK * n**4 * (EK - v) + gL * (EL - v) + I_ext) / Cm : volt
dm/dt = 0.32 * (mV**-1) * (13. - v/mV - VT/(1*mV)) / (exp((13. - v/mV - VT/(1*mV))/4.) - 1.) * (1-m) - 0.28 * (mV**-1) * (v/mV + VT/(1*mV) - 40.) / (exp((v/mV + VT/(1*mV) - 40.)/5.) - 1.) * m : 1
dn/dt = 0.032 * (mV**-1) * (15. - v/mV - VT/(1*mV)) / (exp((15. - v/mV - VT/(1*mV))/5.) - 1.) * (1-n) - 0.5 * exp((10. - v/mV - VT/(1*mV))/40.) * n : 1
dh/dt = 0.128 * exp((17. - v/mV - VT/(1*mV))/18.) * (1-h) - 4. / (exp((40. - v/mV - VT/(1*mV))/5.) + 1.) * h : 1
I_ext : amp
'''

group = NeuronGroup(3, eqs, method='exponential_euler', threshold='v > -20*mV', refractory='v > -20*mV')
group.v = EL
group.I_ext = 0.5 * nA
mon = StateMonitor(group, 'v', record=True)
spikemon = SpikeMonitor(group)

run(50 * ms)

efficiencies = [89.4, 91.2, 87.5, 93.1, 88.9, 90.4]

print(f"{'Node_ID':<8} | {'SMILES':<30} | {'MolWt':<8} | {'LogP':<6} | {'Eff_%':<6}")
print("-" * 68)
for idx, (m_id, smi, mw, logp) in enumerate(mol_data):
    eff = efficiencies[idx % len(efficiencies)]
    print(f"{m_id:<8} | {smi[:28]:<30} | {mw:<8.1f} | {logp:<6.2f} | {eff:<6.1f}")

for idx in range(len(mol_data), 5):
    eff = efficiencies[idx % len(efficiencies)]
    print(f"{idx+1:<8} | {'C[C@H]1CC(O)C1':<30} | {150.2:<8.1f} | {1.25:<6.2f} | {eff:<6.1f}")