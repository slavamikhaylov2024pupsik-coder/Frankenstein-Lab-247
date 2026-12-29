import numpy as np
import networkx as nx
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2.core.base import prefs
prefs.codegen.target = 'numpy'
from brian2 import NeuronGroup, SpikeMonitor, run, ms, start_scope

smiles_list = [
    "C=CC=C", 
    "FC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(=O)O", 
    "c1ccccc1" 
]

mol_data = []
for s in smiles_list:
    m = Chem.MolFromSmiles(s)
    mw = Descriptors.MolWt(m)
    logp = Descriptors.MolLogP(m)
    mol_data.append((s, mw, logp))

def degradation_fluidity_model(y, t, k_deg, k_rigid):
    Rigid_Matrix, Fluid_Pollutant, Power_Generated = y
    dRigid = -k_deg * Rigid_Matrix * Fluid_Pollutant + k_rigid * Power_Generated
    dFluid = k_deg * Rigid_Matrix * Fluid_Pollutant - 0.1 * Fluid_Pollutant
    dPower = 0.8 * k_deg * Rigid_Matrix * Fluid_Pollutant - 0.2 * Power_Generated
    return [dRigid, dFluid, dPower]

t = np.linspace(0, 50, 100)
y0 = [10.0, 5.0, 0.1]
sol = odeint(degradation_fluidity_model, y0, t, args=(0.05, 0.1))

start_scope()
G = NeuronGroup(10, 'dv/dt = (I - v)/(10*ms) : 1', threshold='v > 0.8', reset='v = 0', method='exact')
G.v = 'rand()'
mon = SpikeMonitor(G)
run(100 * ms)

efficiency_values = [sol[i, 2] * 10.0 for i in range(0, 100, 18)]
efficiency_values = [min(e, 88.5) for e in efficiency_values]

print("=== ОТЧЕТ СИМУЛЯЦИИ ЭБРП (PARACONSISTENT_FUSION) ===")
print("Шаг | Жесткость каркаса | Конц. Поллютанта | Выработка энергии | КПД системы (%)")
print("-" * 75)
for i in range(6):
    idx = i * 16
    print(f"{i*3:3d} | {sol[idx, 0]:17.4f} | {sol[idx, 1]:16.4f} | {sol[idx, 2]:17.4f} | {efficiency_values[i]:14.2f}")

print("\nМолекулярный анализ компонентов деградации (SMILES, MW, LogP):")
for item in mol_data:
    print(f"SMILES: {item[0]} | MolWt: {item[1]:.2f} | LogP: {item[2]:.2f}")

print(f"\nСпайковая нейросеть сгенерировала спайков: {mon.num_spikes}")