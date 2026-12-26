import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

smiles_list = [
    "CN1C2=C(C(=CC=C2)OC)N(C3=C1C(=C(C(=C3)OC)OC)OC)C(=O)C4(CC(CCN4)(C)C(=O)OC)O", 
    "CC1=CC2=C(C3=C(C(=C2O1)OC)OC)C(=O)C4=C(C3=O)C=CC(=C4)O" 
]
mols = [Chem.MolFromSmiles(s) for s in smiles_list]
mw_data = [Descriptors.ExactMolWt(m) for m in mols]

def neuron_model(y, t):
    v, i_deg = y
    dvdt = (-v + i_deg) / 10.0
    didt = -i_deg / 5.0 + 0.5
    return [dvdt, didt]

t = np.linspace(0, 50, 10)
sol = odeint(neuron_model, [0.0, 0.0], t)

G = nx.erdos_renyi_graph(5, 0.5, seed=42)
centrality = nx.degree_centrality(G)

time_steps = np.linspace(0, 100, 10)
rigidity = np.sin(time_steps / 5.0) * 50 + 50 
fluidity = 100 - rigidity                      
degradation_power = np.abs(np.cos(time_steps / 5.0)) * 85.0 

cycle_phase = np.where(rigidity > 50, 'CRYSTAL_A', 'FLUID_NON_A')
mw_component = [mw_data[0] if i % 2 == 0 else mw_data[1] for i in range(len(time_steps))]

print(f"{'Time_ms':<10} | {'Rigidity_%':<12} | {'Fluidity_%':<12} | {'Degradation_Power_mW':<22} | {'Cycle_Phase':<15} | {'MW_Component':<15}")
print("-" * 95)
for i in range(len(time_steps)):
    print(f"{time_steps[i]:<10.1f} | {rigidity[i]:<12.2f} | {fluidity[i]:<12.2f} | {degradation_power[i]:<22.2f} | {cycle_phase[i]:<15} | {mw_component[i]:<15.2f}")