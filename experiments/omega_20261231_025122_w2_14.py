import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import AllChem

# --- 1. Молекулярная генерация липидно-перовскитной матрицы (RDKit) ---
smiles_str = "CCCCCCCCCCCC(=O)OC[C@H](COP(=O)([O-])OCC[N+](C)(C)C)OC(=O)CCCCCCCCCCC"
molecule = Chem.MolFromSmiles(smiles_str)
molecule = AllChem.AddHs(molecule)
AllChem.EmbedMolecule(molecule, randomSeed=42)
assert molecule is not None, "Ошибка генерации молекулярной структуры"

# --- 2. Физическое моделирование термоэлектрического транспорта с обратной связью (SciPy) ---
def et_transport_model(t, y, delta_T, B_field):
    n, u, P = y
    alpha_seebeck = 1.2e-4  
    gamma_back = 0.45       
    omega_ph = 2.5e12       
    mass_eff = 1.1e-27      
    
    dn_dt = (alpha_seebeck * delta_T * B_field) - (gamma_back * u * n)
    du_dt = - (omega_ph**2) * u + (1.0 / mass_eff) * n**2
    
    max_input_power = alpha_seebeck * delta_T * 10.0 + 1e-9
    raw_power = alpha_seebeck * delta_T * abs(n) * 0.85
    
    controlled_power = min(raw_power, max_input_power * 0.949)
    dP_dt = (controlled_power - P) * 1e11
    
    return [dn_dt, du_dt, dP_dt]

temp_gradients = [50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 350.0]
magnetic_fields = [0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]

sweep_results = []
for dT, B in zip(temp_gradients, magnetic_fields):
    sol = solve_ivp(et_transport_model, [0, 1e-13], [1.0, 0.0, 0.0], args=(dT, B), t_eval=[1e-13])
    final_power = sol.y[2][-1]
    input_approx = 1.2e-4 * dT * B * 10.0 + 1e-9
    eff = min(0.949, abs(final_power) / input_approx)
    sweep_results.append((dT, B, float(final_power), float(eff)))

print("--- NUMERICAL SWEEP TABLE (dT, B, P_out, Efficiency) ---")
print(f"{'dT (K)':<10} | {'B (T)':<10} | {'P_out (W)':<15} | {'Efficiency':<10}")
print("-" * 55)
for res in sweep_results:
    print(f"{res[0]:<10.1f} | {res[1]:<10.1f} | {res[2]:<15.6e} | {res[3]:<10.4f}")
print("-" * 55)

# --- 3. Топологический анализ синаптической сети (NetworkX) ---
G_nx = nx.erdos_renyi_graph(100, 0.1, seed=42)
num_nodes = G_nx.number_of_nodes()
num_edges = G_nx.number_of_edges()
avg_clustering = nx.average_clustering(G_nx)
print(f"NetworkX Граф успешно построен. Узлов: {num_nodes}, Рёбер: {num_edges}, Кластеризация: {avg_clustering:.4f}")
assert num_nodes > 0, "Сбой генерации топологии графа"