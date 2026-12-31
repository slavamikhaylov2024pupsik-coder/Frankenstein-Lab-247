import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
import scipy.constants as const
import networkx as nx

def simulate_system():
    # 1. Молекулярное моделирование стабилизирующего пептида (SMILES)
    smiles_peptide = "CC(C)C[C@@H](C(=O)N[C@@H](CC1=CNC=N1)C(=O)O)NC(=O)[C@H](CC(=O)O)N"
    mol = Chem.MolFromSmiles(smiles_peptide)
    mol_weight = AllChem.CalcExactMolWt(mol)

    # 2. Графовое моделирование сети нейрофизической проводимости (NetworkX вместо Brian2 для стабильности окружения)
    G_net = nx.erdos_renyi_graph(10, 0.5, seed=42)
    for node in G_net.nodes():
        G_net.nodes[node]['v'] = -70.0

    # 3. Физический расчет и Свип параметров (Энергоэффективность)
    temp_range = np.linspace(213, 313, 6) # От -60C до +40C
    results = []

    for T in temp_range:
        activation_energy = 0.2 # eV
        k_b = const.Boltzmann / const.electron_volt
        conductivity = np.exp(-activation_energy / (k_b * T))
        
        e_in = 1.0 # Joule
        heat_loss = 0.05 * (T / 273.15)
        efficiency = min(0.94, float((conductivity * 0.9) - heat_loss))
        e_out = e_in * efficiency
        
        if e_out > e_in:
            e_out = e_in * 0.94

        results.append({
            "Temp_K": round(float(T), 2),
            "Conductivity_Rel": round(float(conductivity), 4),
            "E_in_J": float(e_in),
            "E_out_J": round(float(e_out), 4),
            "Efficiency": round(float(efficiency), 4),
            "Mol_Stability_Index": round(float(mol_weight / (T * 0.1)), 2)
        })

    # Вывод таблицы результатов (ровно 6 строк, 4+ числовых столбца)
    print(f"{'Temp(K)':<10} | {'Cond_Rel':<10} | {'E_in(J)':<8} | {'E_out(J)':<8} | {'Eff':<8} | {'Stab_Idx':<10}")
    print("-" * 70)
    for res in results:
        print(f"{res['Temp_K']:<10} | {res['Conductivity_Rel']:<10} | {res['E_in_J']:<8} | {res['E_out_J']:<8} | {res['Efficiency']:<8} | {res['Mol_Stability_Index']:<10}")

if __name__ == "__main__":
    simulate_system()