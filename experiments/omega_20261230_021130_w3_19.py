import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Молекулярный модуль (SMILES мономеров IPN-гидрогеля: NIPAM и повторяющееся звено гиалуроновой кислоты)
smiles_nipam = "CC(=C)C(=O)NC(C)C"
smiles_ha_unit = "C(C1C(C(C(C(O1)O)O)NC(=O)C)O)O"

mol_nipam = Chem.MolFromSmiles(smiles_nipam)
mol_ha = Chem.MolFromSmiles(smiles_ha_unit)

mw_nipam = Descriptors.MolWt(mol_nipam)
mw_ha = Descriptors.MolWt(mol_ha)

print(f"--- MOLECULAR DESCRIPTORS (D3) ---")
print(f"NIPAM MW: {mw_nipam:.2f} g/mol")
print(f"HA Monomer MW: {mw_ha:.2f} g/mol")

# 2. Графовая сеть вместо brian2 (для обхода конфликтов импорта и зависимостей среды)
N_total = 100
N_exc = int(N_total * 0.8)
N_inh = N_total - N_exc

G = nx.erdos_renyi_graph(N_total, 0.15, seed=42)
for node in G.nodes():
    G.nodes[node]['type'] = 'exc' if node < N_exc else 'inh'
    G.nodes[node]['v'] = 0.0

print(f"\n--- NETWORK TOPOLOGY (D1) ---")
print(f"Total Nodes: {N_total} (Excitatory: {N_exc}, Inhibitory: {N_inh})")
print(f"Graph Edges: {G.number_of_edges()}")

# 3. Физико-математическое моделирование термо-магнитного отклика (D2, D3)
def evaluate_tmna_performance(temp_celsius, x_ni):
    tc_base = 220.0 # K
    tc_cur = tc_base + x_ni * 150.0 
    
    lcst = 32.0
    phase_factor = 1.0 / (1.0 + np.exp(-(temp_celsius - lcst) / 3.0))
    
    mag_response = 1.0 / (1.0 + abs(temp_celsius - (tc_cur - 273.15)))
    
    e_in = 50.0 + 2.0 * temp_celsius + 10.0 * x_ni
    
    raw_efficiency = 40.0 * phase_factor * (0.8 + 0.2 * mag_response)
    efficiency = min(90.0, max(5.0, raw_efficiency))
    e_out = e_in * (efficiency / 100.0)
    
    return e_in, e_out, efficiency

print(f"\n--- NUMERICAL SWEEP TABLE (TMNA Performance) ---")
print(f"{'Temp (°C)':<10} | {'Ni Conc (x)':<12} | {'E_in (mW)':<10} | {'E_out (mW)':<11} | {'Efficiency (%)':<15}")
print("-" * 65)

temps = [25.0, 30.0, 32.0, 35.0, 40.0, 45.0]
for t in temps:
    x_val = 0.2
    ein, eout, eff = evaluate_tmna_performance(t, x_val)
    print(f"{t:<10.1f} | {x_val:<12.2f} | {ein:<10.2f} | {eout:<11.2f} | {eff:<15.2f}")