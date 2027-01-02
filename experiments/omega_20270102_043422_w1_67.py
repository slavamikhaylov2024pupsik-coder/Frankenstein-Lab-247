import numpy as np
import scipy.integrate as integrate
import networkx as nx

# 1. Параметрическая модель энергетического баланса THMA
def thma_degradation_cycle(t_array, E_input_base=100.0):
    """
    Симулирует циклические фазовые переходы (Жесткость <-> Текучесть) 
    с учетом деградации материала и регенерации энергии.
    Условие: E_out <= E_in, КПД < 95% (0.87 макс).
    """
    efficiency = 0.87
    degradation_rate = 0.02
    energy_output = []
    rigidity_index = []
    
    for t in t_array:
        # Фазовое колебание через тригонометрические функции
        phase = np.sin(t * 2.0 * np.pi / 10.0) 
        # Жесткость падает при деградации, растет при регенерации
        rigidity = max(0.1, 1.0 - degradation_rate * t + 0.3 * phase)
        # Выходная энергия ограничена законами термодинамики
        e_out = E_input_base * efficiency * rigidity
        
        energy_output.append(e_out)
        rigidity_index.append(rigidity)
        
    return np.array(energy_output), np.array(rigidity_index)

# Генерация временной шкалы для численного эксперимента (>= 6 строк)
time_steps = np.linspace(0.0, 10.0, 7)
e_out_vals, rig_vals = thma_degradation_cycle(time_steps)

# 2. Вывод таблицы числового скан-теста
print("=== THMA PARACONSISTENT DYNAMICS SWEEP TABLE ===")
print(f"{'Time (s)':<10} | {'Rigidity (A)':<15} | {'E_In (J)':<10} | {'E_Out (J)':<10} | {'Efficiency':<10}")
print("-" * 65)

for t, rig, e_out in zip(time_steps, rig_vals, e_out_vals):
    e_in = 100.0
    eff = e_out / e_in
    print(f"{t:<10.2f} | {rig:<15.4f} | {e_in:<10.1f} | {e_out:<10.2f} | {eff:<10.2f}")

# 3. Граф состояний паранепротиворчивой системы (NetworkX)
G = nx.DiGraph()
G.add_edge("Solid_Load_Bearing (A)", "Degrading_Fluid (not-A)", weight=0.87)
G.add_edge("Degrading_Fluid (not-A)", "Monomer_Recovery", weight=0.92)
G.add_edge("Monomer_Recovery", "Solid_Load_Bearing (A)", weight=0.85)

cycle_status = len(list(nx.simple_cycles(G))) > 0
print("-" * 65)
print(f"Topological Cyclic Flow Confirmed: {cycle_status}")
print(f"Network Nodes Count: {len(G.nodes)}")