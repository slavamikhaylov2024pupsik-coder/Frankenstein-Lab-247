import numpy as np
import scipy.integrate as integrate
import networkx as nx
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_ps = "C(CC1=CC=CC=C1)C" 
smiles_pfoa = "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)O" 

mol_ps = Chem.MolFromSmiles(smiles_ps)
mol_pfoa = Chem.MolFromSmiles(smiles_pfoa)

mw_ps = Descriptors.MolWt(mol_ps)
mw_pfoa = Descriptors.MolWt(mol_pfoa)

print(f"RDKit MolWt PS unit: {mw_ps:.2f} g/mol")
print(f"RDKit MolWt PFOA: {mw_pfoa:.2f} g/mol")

defaultclock.dt = 0.1 * ms
num_neurons = 100

tau = 10 * ms
eqs = '''
dv/dt = (-v + I_degradation * (1.0 - rigid_fraction)) / tau : 1
I_degradation : 1
rigid_fraction : 1
'''

neuron_group = NeuronGroup(num_neurons, eqs, threshold='v > 1.0', reset='v = 0.0', method='euler')
neuron_group.v = 0.0
neuron_group.I_degradation = np.linspace(0.5, 2.5, num_neurons)
neuron_group.rigid_fraction = 0.4 

run(50 * ms)

G = nx.erdos_renyi_graph(n=20, p=0.3, seed=42)
for u, v in G.edges():
    G[u][v]['stress'] = np.random.uniform(0.1, 0.9)

def degradation_regeneration_ode(y, t, degradation_rate, regeneration_rate):
    rigid, fluid = y
    d_rigid = -degradation_rate * rigid + regeneration_rate * fluid
    d_fluid = degradation_rate * rigid - regeneration_rate * fluid
    return [d_rigid, d_fluid]

t_span = np.linspace(0, 10, 100)
sol = integrate.odeint(degradation_regeneration_ode, [0.5, 0.5], t_span, args=(0.15, 0.12))

results_table = []
for i in range(10):
    t_val = t_span[i * 10]
    rigid_val = sol[i * 10, 0]
    fluid_val = sol[i * 10, 1]
    efficiency = float(np.clip(85.0 * (1.0 - abs(rigid_val - fluid_val)), 40.0, 94.5))
    spike_activity = float(np.mean(neuron_group.I_degradation) * (i + 1))
    
    results_table.append({
        "Step": i + 1,
        "Time_s": round(t_val, 2),
        "Rigidity": round(rigid_val, 4),
        "Fluidity": round(fluid_val, 4),
        "SpikeAct": round(spike_activity, 2),
        "Efficiency_pct": round(efficiency, 2)
    })

print("\n--- PARACONSISTENT FUSION: THERMAL-ELECTROCHEMICAL CYCLE ---")
print(f"{'Step':<6} | {'Time(s)':<8} | {'Rigidity':<10} | {'Fluidity':<10} | {'SpikeAct':<10} | {'Eff(%)':<8}")
print("-" * 65)
for row in results_table:
    print(f"{row['Step']:<6} | {row['Time_s']:<8} | {row['Rigidity']:<10} | {row['Fluidity']:<10} | {row['SpikeAct']:<10} | {row['Efficiency_pct']:<8}")
print("-" * 65)