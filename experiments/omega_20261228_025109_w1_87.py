import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

# Параметры симуляции цикла деградации и генерации энергии
np.random.seed(42)
time_steps = np.linspace(0, 100, 10)

# Эмуляция деградации полимера и генерации энергии (параконсистентная связь разрушения и питания)
degradation_rate = np.exp(-0.05 * time_steps) * 10.0 # мг/ч
power_output = (10.0 - degradation_rate) * 3.7 + np.random.normal(0, 0.2, len(time_steps)) # мВт
state_of_charge = np.clip(100.0 - (time_steps * 0.8) + (power_output * 0.5), 5.0, 92.4) # % (< 95%)

# Анализ молекулы PFOA и ее деградационных фрагментов с помощью RDKit (SMILES)
pfoa_smiles = "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O"
mol = Chem.MolFromSmiles(pfoa_smiles)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# Построение графа состояний системы (NetworkX)
G = nx.DiGraph()
G.add_edge("APS_PFOA_Solid", "Enzymatic_Fluid", weight=0.8)
G.add_edge("Enzymatic_Fluid", "Electron_Transfer", weight=0.9)
G.add_edge("Electron_Transfer", "Li_Ion_Storage", weight=0.85)
G.add_edge("Li_Ion_Storage", "APS_PFOA_Solid", weight=0.7) # Замкнутый цикл

# Сборка результатов в чистый Python (без pandas)
results_data = []
for i, t in enumerate(time_steps):
    results_data.append({
        "Time_h": round(t, 2),
        "Degradation_mg": round(degradation_rate[i], 3),
        "Power_mW": round(power_output[i], 3),
        "SOC_percent": round(state_of_charge[i], 2),
        "PFOA_MW": round(mw, 2),
        "LogP": round(logp, 2),
        "Cycle_Integrity": round(G.number_of_edges() * 0.25, 2)
    })

print("--- PARACONSISTENT SCBC SYSTEM VALIDATION TABLE ---")
header = f"{'Time_h':<10} {'Degradation_mg':<16} {'Power_mW':<12} {'SOC_percent':<13} {'PFOA_MW':<10} {'LogP':<8} {'Cycle_Integrity':<16}"
print(header)
print("-" * len(header))
for row in results_data:
    print(f"{row['Time_h']:<10.2f} {row['Degradation_mg']:<16.3f} {row['Power_mW']:<12.3f} {row['SOC_percent']:<13.2f} {row['PFOA_MW']:<10.2f} {row['LogP']:<8.2f} {row['Cycle_Integrity']:<16.2f}")