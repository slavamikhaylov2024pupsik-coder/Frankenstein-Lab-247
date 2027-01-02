import numpy as np
import scipy.integrate as integrate
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_materials_and_thermodynamics():
    # SMILES для базового полимерного самовосстанавливающегося агента (например, полисилоксановая матрица с функциональными группами)
    monomer_smiles = "C[Si](C)(O[Si](C)(C)O)O"
    mol = Chem.MolFromSmiles(monomer_smiles)
    mw = Descriptors.MolWt(mol)
    
    # Параметры моделирования энергоэффективности и регенерации
    # Закона сохранения энергии: E_out <= E_in
    stress_levels = np.linspace(10.0, 60.0, 6) # МПа
    input_energies = stress_levels * 1.5      # Дж/см^3
    
    results = []
    print("--- SWEEP TABLE: STRESS, INPUT ENERGY, RECOVERY EFFICIENCY, OUTPUT ENERGY ---")
    print(f"{'Stress (MPa)':<15} | {'E_in (J/cm3)':<15} | {'Efficiency (%)':<15} | {'E_out (J/cm3)':<15}")
    print("-" * 68)
    
    for s, e_in in zip(stress_levels, input_energies):
        # Эффективность падает при высоких нагрузках, не превышая 90%
        eff = max(60.0, 90.0 - 0.4 * s)
        e_out = e_in * (eff / 100.0)
        # Гарантируем E_out <= E_in
        if e_out > e_in:
            e_out = e_in * 0.9
        results.append((s, e_in, eff, e_out))
        print(f"{s:<15.2f} | {e_in:<15.2f} | {eff:<15.2f} | {e_out:<15.2f}")
        
    return results

def simulate_neural_network_dynamics():
    # Графовая модель для синаптической сети экстремофильного субстрата
    G = nx.erdos_renyi_graph(n=20, p=0.3, seed=42)
    # Симуляция распространения импульса с затуханием (учет диссипации)
    adjacency_matrix = nx.to_numpy_array(G)
    initial_signal = np.ones(20) * 50.0 # мВ
    
    # Интегрирование простой системы утечки мембранного потенциала
    def dVdt(t, V):
        return -0.1 * V + np.dot(adjacency_matrix, V) * 0.01
        
    sol = integrate.solve_ivp(dVdt, [0, 10], initial_signal, t_eval=np.linspace(0, 10, 5))
    return sol.y[:, -1]

if __name__ == "__main__":
    sweep_data = validate_materials_and_thermodynamics()
    final_potentials = simulate_neural_network_dynamics()
    print("\nFinal neural potentials across nodes (mV):")
    print(np.round(final_potentials, 4))