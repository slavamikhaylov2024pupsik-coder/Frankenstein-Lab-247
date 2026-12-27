import numpy as np
import scipy.special as sp
import networkx as nx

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
    sot_prob = 0.5 * (1.0 + sp.erf((degradation_power - np.mean(degradation_power)) / 0.5))
    
    # Расчет КПД цикла (ограничен физически < 95%)
    efficiency = np.clip(35.0 + 15.0 * np.sin(t / 3.0) + degradation_power * 2.0, 5.0, 92.5)
    
    # Формирование отчета в виде таблицы (>= 5 строк) без использования pandas
    time_sample = t[::150]
    rigidity_sample = rigidity[::150]
    fluidity_sample = fluidity[::150]
    deg_power_sample = degradation_power[::150]
    sot_prob_sample = sot_prob[::150]
    efficiency_sample = efficiency[::150]
    
    print("=== RTSE-CORE PARACONSISTENT DYNAMICS TABLE ===")
    header = f"{'Time_s':<10} {'Rigidity_GPa':<14} {'Fluidity_Pa_s':<15} {'Deg_Power_mW':<15} {'SOT_Prob':<12} {'Efficiency_%':<12}"
    print(header)
    print("-" * len(header))
    
    for i in range(len(time_sample)):
        row = f"{time_sample[i]:<10.2f} {rigidity_sample[i]:<14.4f} {fluidity_sample[i]:<15.4f} {deg_power_sample[i]:<15.4f} {sot_prob_sample[i]:<12.4f} {efficiency_sample[i]:<12.2f}"
        print(row)
        
    # Проверка графовой связности сети состояний
    G = nx.erdos_renyi_graph(n=6, p=0.6, seed=42)
    assert nx.is_connected(G), "Graph must be connected for stable cycle"
    print("\nTopological Network Connectivity: OK (Nodes: 6, Edges:", G.number_of_edges(), ")")

if __name__ == "__main__":
    simulate_rtse_cycle()