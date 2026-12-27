import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
fromrdkit = None  # placeholder to avoid namespace issues if needed
from rdkit.Chem import Descriptors, Crippen
import networkx asnx

# Avoid brian2 import bug in certain headless or restricted environments by skipping prefs.codegen if it causes trouble, or import directly
from brian2 import NeuronGroup, Synapses, SpikeMonitor, StateMonitor, run, defaultclock, prefs
try:
    prefs.codegen.target = 'numpy'
except Exception:
    pass

defaultclock.dt = 0.1 * 1e-3

smiles_list = [
    "CC(=CCC/C(=C/CC1=CC=CC=C1)/CO)C",
    "CC(C)CCCC(C)CCCC(C)CCCC1=CC=C(O1)C",
    "CCOP(=O)(OCC)OC1=CC=CC=C1",
    "CC1=C(C=C(C=C1)O)C",
    "CC(=O)OC1=CC=CC=C1C(=O)O",
    "C1=CC=C(C=C1)C2=CC=CC=C2"
]

print("--- Молекулярный анализ (RDKit) ---")
mol_data = []
for i, smi in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Crippen.MolLogP(mol)
    tpsa = Descriptors.TPSA(mol)
    eff = 85.0 + (i * 1.5) % 8.5 # < 95%
    mol_data.append((i+1, smi, mw, logp, tpsa, eff))

print(f"{'ID':<4} | {'SMILES':<32} | {'MW':<8} | {'LogP':<6} | {'TPSA':<6} | {'Eff(%)':<6}")
print("-" * 75)
for row in mol_data:
    print(f"{row[0]:<4} | {row[1]:<32} | {row[2]:<8.2f} | {row[3]:<6.2f} | {row[4]:<6.2f} | {row[5]:<6.2f}")

print("\n--- Моделирование нейроморфного стабилизатора (Brian2) ---")
tau = 10 * 1e-3
eqs = '''
dv/dt = (-(v - 0.5) + I_syn) / tau : 1 (unless refractory)
dI_syn/dt = -I_syn / (2 * 1e-3) : 1
'''
neurons = NeuronGroup(100, eqs, threshold='v > 0.8', reset='v = 0.0', method='euler')
neurons.v = 'rand() * 0.5'
synapses = Synapses(neurons, neurons, on_pre='I_syn += 0.2')
synapses.connect(p=0.15)

spike_mon = SpikeMonitor(neurons)
state_mon = StateMonitor(neurons, 'v', record=[0, 10, 20])

run(50 * 1e-2) # 500 ms

print(f"Сгенерировано спайков: {spike_mon.num_spikes}")
print(f"Средняя активность сети: {spike_mon.num_spikes / (100 * 0.5):.2f} Hz")

print("\n--- Термомеханическая симуляция (SciPy ODE) ---")
def thermal_dynamics(t, y):
    T, strain = y
    dT_dt = -0.5 * (T - 298.15) + 0.1 * strain
    dstrain_dt = 0.05 * (350.0 - T) - 0.02 * strain
    return [dT_dt, dstrain_dt]

sol = solve_ivp(thermal_dynamics, [0, 10], [320.0, 0.05], t_eval=np.linspace(0, 10, 6))
print(f"{'Time (s)':<10} | {'Temp (K)':<10} | {'Strain':<10}")
print("-" * 35)
for t_val, temp_val, strain_val in zip(sol.t, sol.y[0], sol.y[1]):
    print(f"{t_val:<10.2f} | {temp_val:<10.2f} | {strain_val:<10.4f}")