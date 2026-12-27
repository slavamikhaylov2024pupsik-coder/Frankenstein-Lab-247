import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

# 1. Химический анализ компонентов (RDKit)
smiles_nicotine = "CN1CCC[C@H]1C2=CN=CC=C2"
mol = Chem.MolFromSmiles(smiles_nicotine)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

print(f"[RDKit] Nicotine core MW: {mw:.2f}, LogP: {logp:.2f}")

# 2. Физико-математическая модель саморазрушающегося цикла (SciPy ODE)
def degradation_power_cycle(y, t, k_deg, k_gen, alpha):
    M, P, I = y
    dM_dt = -k_deg * M * P + alpha * (1.0 / (1.0 + M))
    dP_dt = -0.5 * k_deg * M * P + 0.1
    dI_dt = k_gen * (k_deg * M * P) - 0.05 * I
    return [dM_dt, dP_dt, dI_dt]

t = np.linspace(0, 100, 200)
y0 = [100.0, 50.0, 0.0]
params = (0.015, 0.04, 0.1)
sol = odeint(degradation_power_cycle, y0, t, args=params)

# 3. Топологический анализ сети биоэлектрогенеза (NetworkX)
G = nx.erdos_renyi_graph(10, 0.5, seed=42)
for node in G.nodes():
    G.nodes[node]['v'] = -65.0
    G.nodes[node]['u'] = -13.0
centrality = nx.degree_centrality(G)

# 4. Сводная таблица результатов (>= 6 строк, без pandas)
time_points = [0, 20, 40, 60, 80, 100]
table_rows = []

for tp in time_points:
    idx = np.argmin(np.abs(t - tp))
    m_val = sol[idx, 0]
    p_val = sol[idx, 1]
    i_val = sol[idx, 2]
    eff = min(94.9, 50.0 + i_val * 1.5)
    deg_rate = params[0] * m_val * p_val
    table_rows.append((tp, round(m_val, 2), round(p_val, 2), round(i_val, 2), round(deg_rate, 4), round(eff, 2)))

print("\n[PARACONSISTENT_FUSION] SP-BER Reactor Performance Table:")
header = f"{'Time_h':<10} | {'Matrix_Mass_mg':<16} | {'Pollutant_mgL':<15} | {'Current_uAcm2':<15} | {'Deg_Rate':<10} | {'Efficiency_pct':<15}"
print(header)
print("-" * len(header))
for row in table_rows:
    print(f"{row[0]:<10} | {row[1]:<16} | {row[2]:<15} | {row[3]:<15} | {row[4]:<10} | {row[5]:<15}")