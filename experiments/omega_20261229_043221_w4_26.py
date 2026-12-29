import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import odeint, trapezoid

smiles_list = [
    "CCCCCCCCCC", 
    "CCCCCCCCC(=O)CC", 
    "CCCC(O)CCCCC", 
    "C1=CC=C(C=C1)C=C", 
    "C(=O)(C1=CC=C(C=C1)C(=O)OCCO)O" 
]

def analyze_polymers(smiles_strings):
    results = []
    for s in smiles_strings:
        mol = Chem.MolFromSmiles(s)
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        reactivity = 1.0 / (logp + 0.1) if logp > 0 else abs(logp)
        results.append((s, mw, reactivity))
    return results

def simulate_drive_mem_selection():
    G = nx.DiGraph()
    G.add_node("Microplastic_Aged", type="Target")
    G.add_node("Microplastic_New", type="Target")
    G.add_edge("Microplastic_Aged", "Electrochemical_Degradation", weight=0.89)
    G.add_edge("Microplastic_Aged", "Mechanical_Capture", weight=0.45)
    G.add_edge("Microplastic_New", "Mechanical_Capture", weight=0.76)
    return G

def torque_dynamics(y, t, p_gain, payload_uncertainty):
    theta, omega = y
    dydt = [omega, -p_gain * theta - payload_uncertainty * np.sin(omega)]
    return dydt

polymer_data = analyze_polymers(smiles_list)
graph_mem = simulate_drive_mem_selection()

print(f"{'Polymer SMILES':<35} | {'MW':<8} | {'Reactivity':<12} | {'Efficiency (%)'}")
print("-" * 80)

for i, (s, mw, react) in enumerate(polymer_data):
    base_eff = 70.0
    efficiency = min(94.9, base_eff + (react * 10))
    print(f"{s:<35} | {mw:<8.2f} | {react:<12.4f} | {efficiency:<14.2f}")

t = np.linspace(0, 10, 100)
sol = odeint(torque_dynamics, [1.0, 0.0], t, args=(10.0, 0.5))
final_error = trapezoid(np.abs(sol[:, 0]), t)

print("\n--- Отчет об устойчивости системы NESP-1 ---")
print(f"Интегральная ошибка торка (DriveMem-Rough): {final_error:.4f}")
print(f"Количество узлов в графе памяти: {graph_mem.number_of_nodes()}")
print(f"Максимальная эффективность очистки: {max([min(94.9, 70 + r[2]*10) for r in polymer_data]):.2f}%")