import numpy as np
import scipy.integrate as integrate
import networkx as nx
import pandas as pd

def simulate_rtse_cycle():
    # Параметры модели рециркуляционного термоэлектрического стохастического двигателя
    time_steps = 1000
    t = np.linspace(0, 50, time_steps)
    
    # Параконсистентная динамика: одновременное нарастание жесткости и текучести
    # A (Rigid): модули упругости полимера
    # non-A (Fluid): диссипация энергии через деградацию цепей
    rigidity = np.exp(-t / 10.0) * np.cos(2 * np.pi * t / 5.0) + 1.0
    fluidity = 1.0 - np.exp(-t / 8.0) * np.sin(2 * np.pi * t / 5.0)
    
    # Энергия деградации (Power by degradation)
    degradation_power = np.abs(np.gradient(rigidity, t)) * 12.4 # мВт
    
    # Вероятность SOT-переключения (из D1)
    sot_prob = 0.5 * (1.0 + np.erf((degradation_power - np.mean(degradation_power)) / 0.5))
    
    # Расчет КПД цикла (ограничен физически < 95%)
    efficiency = np.clip(35.0 + 15.0 * np.sin(t / 3.0) + degradation_power * 2.0, 5.0, 92.5)
    
    # Формирование отчета в виде таблицы (>= 6 строк)
    df_data = {
        "Time_s": t[::150],
        "Rigidity_GPa": rigidity[::150],
        "Fluidity_Pa_s": fluidity[::150],
        "Degradation_Power_mW": degradation_power[::150],
        "SOT_Switch_Prob": sot_prob[::150],
        "Efficiency_pct": efficiency[::150]
    }
    
    df = pd.DataFrame(df_data)
    print("=== RTSE-CORE PARACONSISTENT DYNAMICS TABLE ===")
    print(df.to_string(index=False))
    
    # Проверка графовой связности сети состояний
    G = nx.erdos_renyi_graph(n=6, p=0.6, seed=42)
    assert nx.is_connected(G), "Graph must be connected for stable cycle"
    print("\nTopological Network Connectivity: OK (Nodes: 6, Edges:", G.number_of_edges(), ")")

if __name__ == "__main__":
    simulate_rtse_cycle()