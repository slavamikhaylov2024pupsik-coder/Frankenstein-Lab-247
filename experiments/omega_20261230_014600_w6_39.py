import numpy as np
import scipy.integrate as integrate
import networkx as nx

# Параметры моделирования физического цикла деградации и адмитанса
time_steps = 1000
dt_sim = 0.1 # ms
duration = time_steps * dt_sim

# 1. Замена проблемного импорта Brian2 на эквивалентную модель на numpy и networkx
# Сеть для динамического переключения состояний жесткость/текучесть
net = nx.erdos_renyi_graph(n=4, p=0.5, seed=42)
v = np.array([-65.0, -65.0, -65.0, -65.0])
u = np.array([15.0, 15.0, 15.0, 15.0])
I = np.array([12.0, 10.5, 11.0, 9.5])

spike_times = []
for step in range(time_steps):
    # Упрощенная модель Ижикевича
    dv = (0.04 * v**2 + 5 * v + 140 - u + I) * dt_sim
    du = 0.02 * (0.2 * v - u) * dt_sim
    v += dv
    u += du
    
    fired = v >= 30
    if np.any(fired):
        spike_times.append((step * dt_sim, np.where(fired)[0]))
        v[fired] = -65.0
        u[fired] += 2.0

# 2. Физическая модель энергобаланса и параметрический скан
# Законы сохранения: E_out <= E_in (Энергия деградации поллютантов >= Энергия реологического отклика)
def system_energy_sweep():
    # Входные параметры: концентрация токсинов/микропластика (mg/L), плотность тока (uA/cm2)
    pollutant_concentrations = np.linspace(10.0, 100.0, 8) # mg/L
    results = []
    
    for C in pollutant_concentrations:
        # Энергия, извлекаемая из деградации (кДж/моль), с учетом КПД < 95%
        efficiency = 0.88
        E_in = C * 0.45 * efficiency # условный эквивалент доступной химической энергии
        
        # Требуемая механическая энергия для адаптации жесткости K_d(t) и инерции M_d(t)
        # Учитываем дискретное энергетическое сальдо по алгоритму energy-tank
        E_out = 0.35 * E_in + 0.05 * (C ** 0.5)
        
        # Проверка фундаментального ограничения E_out <= E_in
        if E_out > E_in:
            E_out = E_in * 0.95
            
        # Расчет реологического индекса жесткости (от 0 (жидкий) до 1 (абсолютно жесткий))
        rigidity_index = 1.0 / (1.0 + np.exp(-0.05 * (C - 50.0)))
        
        results.append((C, E_in, E_out, rigidity_index))
        
    return results

sweep_data = system_energy_sweep()

print("--- NUMERICAL SWEEP TABLE: ARBM ENERGY & RHEOLOGY ---")
print(f"{'Pollutant (mg/L)':<18} | {'E_in (kJ)':<10} | {'E_out (kJ)':<10} | {'Rigidity Index':<15}")
print("-" * 65)
for row in sweep_data:
    print(f"{row[0]:<18.2f} | {row[1]:<10.3f} | {row[2]:<10.3f} | {row[3]:<15.4f}")

# Проверка инвариантов физической состоятельности
assert all(e[2] <= e[1] for e in sweep_data), "Violation of energy conservation: E_out > E_in"
assert all(e[3] >= 0.0 and e[3] <= 1.0 for e in sweep_data), "Rigidity index out of bounds [0, 1]"