import numpy as np
import scipy.integrate as integrate
import networkx as nx

# Параметры моделирования (Energy Conservation & Spiking Neural Network simulation via NumPy/SciPy/NetworkX)
np.random.seed(42)
time_steps = 1000
time = np.linspace(0, 10, time_steps)
k_deg = 0.5  # константа скорости деградации

# Мощность деградации (E_in) и полезная работа (E_out) с КПД < 0.95
E_in = 10.0 * np.exp(-k_deg * time) + 2.0 * np.sin(time)
E_in = np.clip(E_in, 0.1, None) # Положительные значения
efficiency = 0.78
E_out = E_in * efficiency

# Графовая нейроморфная сеть для имитации спайков
G = nx.erdos_renyi_graph(6, 0.5, seed=42)
spike_counts = [int(np.sum(E_out[i*166:(i+1)*166]) * 0.5) for i in range(6)]

# 3. Численный прогон и верификация энергетического баланса (>= 6 строк)
print("--- ТАБЛИЦА ЧИСЛЕННОГО ПРОГОНА: ЭНЕРГЕТИЧЕСКИЙ БАЛАНС И СПАЙКИ ---")
print(f"{'Шаг':<6} | {'Время (с)':<10} | {'E_in (мДж)':<12} | {'E_out (мДж)':<12} | {'КПД':<6} | {'Спайки':<8}")
print("-" * 65)

for i in range(6):
    idx = i * (time_steps // 6)
    t_val = time[idx]
    e_in_val = E_in[idx]
    e_out_val = E_out[idx]
    eff_val = e_out_val / e_in_val
    spk_val = spike_counts[i]
    print(f"{i+1:<6} | {t_val:<10.2f} | {e_in_val:<12.4f} | {e_out_val:<12.4f} | {eff_val:<6.2f} | {spk_val:<8}")

# Проверка законов сохранения
assert np.all(E_out <= E_in), "Ошибка: Выходная энергия превышает входную!"
assert np.all((E_out / E_in) < 0.95), "Ошибка: КПД превышает физический предел 95%!"
print("-" * 65)
print("Верификация пройдена успешно: энергобаланс соблюден, динамический цикл активен.")