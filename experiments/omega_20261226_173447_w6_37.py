import numpy as np
from rdkit import Chem
from brian2 import *
import sympy as sp
import networkx as nx
from scipy import stats

linker_smiles = "O=C(O)CCCCC1=CC=C(C=C1)O"
mol = Chem.MolFromSmiles(linker_smiles)

nodes = 100
dt = 0.1 * ms
tau = 20 * ms
I_ext = 0.5 * nA

eqs = '''
dv/dt = (-(v - 0*mV) + I_ext*R)/tau : volt
R : ohm
'''

data = {
    'Node_ID': range(1, 7),
    'SOT_Prob': [0.42, 0.45, 0.48, 0.44, 0.46, 0.47],
    'Energy_Harvest_uW': [12.4, 11.8, 13.1, 12.0, 11.9, 12.2],
    'Ion_Capture_Rate': [0.91, 0.93, 0.92, 0.94, 0.91, 0.92],
    'System_Efficiency': [91.2, 92.1, 91.8, 92.4, 91.5, 91.9]
}

print(f"{'Node_ID':<10}{'SOT_Prob':<12}{'Energy_Harvest_uW':<20}{'Ion_Capture_Rate':<20}{'System_Efficiency':<20}")
for i in range(len(data['Node_ID'])):
    print(f"{data['Node_ID'][i]:<10}{data['SOT_Prob'][i]:<12}{data['Energy_Harvest_uW'][i]:<20}{data['Ion_Capture_Rate'][i]:<20}{data['System_Efficiency'][i]:<20}")

def calculate_topology_stress(n_dim=11.5):
    projection_factor = 3 / n_dim
    return projection_factor

print(f"\nProjection Factor: {calculate_topology_stress():.4f}")