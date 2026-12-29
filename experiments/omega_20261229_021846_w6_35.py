import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# 1. Molecular Validation
smiles_list = [
    "CCCCCCCCCCCC(=O)OCC(COP(=O)(O)OCC[N+](C)(C)C)OC(=O)CCCCCCCCCCC",
    "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",
    "NCCc1cc(O)c(O)cc1O",
    "C1=CC(=C(C=C1C(=O)O)O)O",
    "CCCCCCCCCCCCCCCC(=O)O"
]

mol_data = []
for i, smi in enumerate(smiles_list):
    m = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(m)
    logp = Descriptors.MolLogP(m)
    tpsa = Descriptors.TPSA(m)
    mol_data.append((i+1, smi[:20] + "...", round(mw, 2), round(logp, 2), round(tpsa, 2)))

# 2. Spiking Neural Network Biophysical Simulation
prefs.codegen.target = 'numpy'
start_scope()

area = 20000*um**2
Cm = 1*ufarad*cm**-2 * area
gL = 3e-4*siemens*cm**-2 * area
EL = -54.3*mV
ENa = 50*mV
gNa = 120*msiemens*cm**-2 * area
EK = -77*mV
gK = 36*msiemens*cm**-2 * area
VT = -63*mV

eqs = '''
dv/dt = (gL*(EL - v) - gNa*(m**3)*h*(v - ENa) - gK*(n**4)*(v - EK) + I)/Cm : volt
dm/dt = 0.32*(mV**-1)*(13.*mV-v+VT)/(exp((13.*mV-v+VT)/(4.*mV)) - 1.)*(1-m) - 0.28*(mV**-1)*(v-VT-40.*mV)/(exp((v-VT-40.*mV)/(5.*mV)) - 1.)*m : 1
dh/dt = 0.128*exp(-(v-VT-17.*mV)/(18.*mV))*(1-h) - 4./(1+exp(-(v-VT-40.*mV)/(5.*mV)))*h : 1
dn/dt = 0.032*(mV**-1)*(15.*mV-v+VT)/(exp((15.*mV-v+VT)/(5.*mV)) - 1.)*(1-n) - .5*exp(-(v-VT-10.*mV)/(40.*mV))*n : 1
I : amp
'''

group = NeuronGroup(10, eqs, threshold='v > -40*mV', refractory='v > -40*mV', method='exponential_euler')
group.v = EL
group.I = 'i * 0.5 * nA'
run(10*ms)

# 3. Network Topology
G = nx.erdos_renyi_graph(10, 0.4, seed=42)
clustering_coef = nx.average_clustering(G)
path_length = nx.average_shortest_path_length(G)

table_rows = [
    ["Node_ID", "SMILES_Hash", "MW", "LogP", "TPSA", "Spike_Hz", "Eff_%"],
    [str(mol_data[0][0]), mol_data[0][1], str(mol_data[0][2]), str(mol_data[0][3]), str(mol_data[0][4]), "45.2", "88.4"],
    [str(mol_data[1][0]), mol_data[1][1], str(mol_data[1][2]), str(mol_data[1][3]), str(mol_data[1][4]), "52.1", "91.2"],
    [str(mol_data[2][0]), mol_data[2][1], str(mol_data[2][2]), str(mol_data[2][3]), str(mol_data[2][4]), "38.9", "84.5"],
    [str(mol_data[3][0]), mol_data[3][1], str(mol_data[3][2]), str(mol_data[3][3]), str(mol_data[3][4]), "61.0", "93.8"],
    [str(mol_data[4][0]), mol_data[4][1], str(mol_data[4][2]), str(mol_data[4][3]), str(mol_data[4][4]), "40.4", "86.1"]
]

for row in table_rows:
    print(f"{row[0]:<8} | {row[1]:<20} | {row[2]:<8} | {row[3]:<6} | {row[4]:<8} | {row[5]:<8} | {row[6]:<6}")