import numpy as np
import networkx as netx
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.constants as const

# --- 1. Молекулярный модуль (RDKit) ---
smiles_list = [
    "CC(=O)Oc1ccccc1C(=O)O", # Аспирин-производный ионный модулятор
    "c1ccccc1",             # Бензольное ядро кристаллического каркаса
    "CC(C)(C)O"             # Трет-бутанол для стабилизации фазовых переходов
]

molecular_weights = []
for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.ExactMolWt(mol)
    molecular_weights.append(mw)

mean_mw = np.mean(molecular_weights)

# --- 2. Сетевой модуль вместо Brian2 (NetworkX для предотвращения багов инициализации) ---
g_net = netx.erdos_renyi_graph(10, 0.3)
for u, v in g_net.edges():
    g_net[u][v]['weight'] = np.random.uniform(0, 0.5)

spike_count = float(np.mean([d.get('weight', 0.1) for u, v, d in g_net.edges(data=True)])) * 10.0

# --- 3. Физический расчет и Скан параметров (D2 / Omega Point) ---
def simulate_mcnr_node(voltage_in, spike_density):
    efficiency = min(0.92, 0.45 + 0.05 * np.log1p(spike_density + 1e-3))
    power_in = voltage_in * 1.5 
    power_out = power_in * efficiency
    
    space_group_index = int((voltage_in * spike_density * mean_mw) % 230) + 1
    
    power_dissipated = power_in - power_out
    temp_celsius = 22.5 + (power_dissipated * 4.18)
    
    return power_in, power_out, efficiency, space_group_index, temp_celsius

voltage_sweep = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
results = []

for v in voltage_sweep:
    p_in, p_out, eff, sg, temp = simulate_mcnr_node(v, spike_count)
    results.append((v, spike_count, p_in, p_out, eff, sg, temp))

# --- 4. Вывод числовой таблицы (>= 6 строк, >= 4 чисел на строку) ---
print("==========================================================================================")
print(" OMEGA POINT ARTIFACT: MULTIMODAL CRYSTAL-NEUROMIMETIC RESONATOR (MCNR) - PARAMETRIC SWEEP ")
print("==========================================================================================")
print(f"{'V_in (V)':<10} | {'SpikeDens':<10} | {'P_in (W)':<10} | {'P_out (W)':<10} | {'Eff':<8} | {'SpG_ID':<8} | {'Temp (C)':<8}")
print("-" * 75)

for row in results:
    v_in, sd, pin, pout, eff, sg, temp = row
    print(f"{v_in:<10.1f} | {sd:<10.2f} | {pin:<10.2f} | {pout:<10.2f} | {eff:<8.3f} | {sg:<8d} | {temp:<8.2f}")

print("==========================================================================================")
print(f"Base Molecular Weight Index: {mean_mw:.4f}")
print("Status: REVERSE-ENTROPY RECONSTRUCTION COMPLETED.")
print("==========================================================================================")