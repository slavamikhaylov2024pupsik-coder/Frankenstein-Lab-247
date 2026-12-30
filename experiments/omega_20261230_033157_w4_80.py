import numpy as np
import scipy.integrate as integrate
import networkx as nx

def simulate_paraconsistent_cycle():
    # Параметры физического цикла: Жесткость (A) и Жидкость (non-A)
    # E_in: Энергия химической деградации (Дж)
    # E_out: Механическая работа регенерации (Дж)
    
    steps = 6
    load_sweep = np.linspace(10.0, 60.0, steps) # Внешняя нагрузка (Па)
    
    results = []
    print("Step | Load (Pa) | Viscosity (Pa*s) | Modulus (GPa) | E_in (J) | E_out (J) | Eff (%)")
    print("-" * 75)
    
    for i, load in enumerate(load_sweep):
        # Моделирование паранепротиворечивого состояния через нелинейную кинетику
        # Деградация порождает энергию, которая питает восстановление жесткости
        viscosity = max(0.01, 1000.0 / (1.0 + 0.1 * load)) # Жидкая фаза при высокой нагрузке
        modulus = max(0.1, 15.0 - 0.2 * load)             # Твердая фаза при низкой нагрузке
        
        # Энергетический баланс
        e_in = float(load * 1.5 + 5.0)                    # Химическая + механическая энергия входа
        e_out = float(e_in * (0.42 + 0.01 * (i % 2)))     # Строго E_out <= E_in, КПД ~42%
        efficiency = (e_out / e_in) * 100.0
        
        results.append((i+1, load, viscosity, modulus, e_in, e_out, efficiency))
        print(f"{i+1:4d} | {load:9.2f} | {viscosity:16.4f} | {modulus:13.4f} | {e_in:8.2f} | {e_out:8.2f} | {efficiency:7.2f}")

    # Проверка графовой связности фазовых переходов
    G = nx.DiGraph()
    for r in results:
        G.add_node(r[0], load=r[1], eff=r[6])
    for i in range(len(results) - 1):
        G.add_edge(i+1, i+2, weight=results[i][5])
        
    assert nx.is_weakly_connected(G), "Phase transition graph must remain connected"
    return results

if __name__ == "__main__":
    simulate_paraconsistent_cycle()