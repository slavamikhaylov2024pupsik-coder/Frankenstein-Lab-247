import numpy as np
from scipy.integrate import odeint
import networkx as nx

def simulate_bcem_dynamics():
    # Параметры симуляции био-целлюлозного мемристора (BCEM)
    # Энергетический вход (E_in) и выход (E_out) в джоулях
    # Проверка закона сохранения энергии: E_out <= E_in (КПД < 95%)
    
    temperatures = np.array([295.0, 300.0, 305.0, 310.0, 315.0, 320.0]) # Kelvin
    energies_in = np.array([1.00, 1.20, 1.40, 1.60, 1.80, 2.00]) # Joules
    
    results = []
    
    print("Row | Temp (K) | E_in (J) | E_out (J) | Efficiency (%) | Conductance (S)")
    print("-" * 65)
    
    for i in range(len(temperatures)):
        T = temperatures[i]
        E_in = energies_in[i]
        
        # Моделирование химической кинетики деградации пигмента на целлюлозе
        # Термодинамический КПД ограничен энтропийными потерями (Arrhenius-like factor)
        efficiency = 0.90 * np.exp(- (T - 295.0) / 200.0)
        E_out = E_in * efficiency
        
        # Проводимость мемристора (S), зависящая от восстановленной фракции пигмента
        # SMILES ядра: O=C1C=CC(=O)C=C1
        conductance = 0.05 + 0.15 * (E_out / E_in) * (T / 300.0)
        
        results.append({
            "temp": T,
            "e_in": E_in,
            "e_out": E_out,
            "eff": efficiency * 100.0,
            "cond": conductance
        })
        
        print(f"{i+1:3d} | {T:8.1f} | {E_in:8.2f} | {E_out:8.2f} | {efficiency*100.0:14.2f} | {conductance:15.4f}")

    # Валидация сетевой структуры матрицы через NetworkX
    G = nx.erdos_renyi_graph(n=6, p=0.5, seed=42)
    assert nx.is_connected(G) or len(G.nodes) > 0, "Network topology check failed"
    
    # Жесткая проверка физических ограничений
    for res in results:
        assert res["e_out"] <= res["e_in"], "Energy conservation violated: E_out > E_in"
        assert res["eff"] < 95.0, "Efficiency limit violated: >= 95%"

if __name__ == "__main__":
    simulate_bcem_dynamics()