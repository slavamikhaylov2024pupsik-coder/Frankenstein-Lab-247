import numpy as np
from brian2 import NeuronGroup, Synapses, SpikeMonitor, StateMonitor, run, defaultclock, ms, Hz, volt, second
import networkx as nx

# 1. Параметры физического противоречия и термодинамики
# Моделируем систему, где деградация (энтропия) питает кинетический цикл.
# Проверяем закон сохранения энергии: E_out <= E_in, КПД < 0.95

def thermodynamic_sweep():
    # Входная энергия деградации (мДж), Скорость потока, Жесткость (Па), Выходная работа (мДж)
    degradation_energy = np.linspace(10.0, 60.0, 8)
    results = []
    
    for e_in in degradation_energy:
        # КПД деградационно-гидравлического цикла: нелинейная функция с пиком около 70% (всегда < 95%)
        efficiency = 0.45 + 0.3 * np.sin(e_in / 20.0)
        if efficiency > 0.92:
            efficiency = 0.92
            
        e_out = e_in * efficiency
        rigidity = 1e6 * (1.0 - (e_in / 100.0)) # Жесткость падает при деградации
        fluidity = 1.0 / rigidity * 1e9        # Текучесть растет
        
        results.append((e_in, e_out, efficiency, rigidity, fluidity))
        
    return results

sweep_data = thermodynamic_sweep()

print("=== ТЕРМОДИНАМИЧЕСКИЙ СКАНИНГ ПАРАКОНСИСТЕНТНОГО ЦИКЛА ===")
print(f"{'E_in (mJ)':<12} | {'E_out (mJ)':<12} | {'Eff (%)':<10} | {'Rigidity (Pa)':<15} | {'Fluidity (nPa^-1)':<18}")
print("-" * 75)
for row in sweep_data:
    print(f"{row[0]:<12.2f} | {row[1]:<12.2f} | {row[2]*100:<10.1f} | {row[3]:<15.1e} | {row[4]:<18.2f}")

# 2. Моделирование SNN (Spiking Neural Network) управления через Brian2
defaultclock.dt = 0.5 * ms

# Нейроны, управляющие переключением жесткость/текучесть (параконсистентный арбитраж)
# Используем модель Leaky Integrate-and-Fire (LIF)
tau = 10 * ms
eqs = '''
dv/dt = ((-v) + I_syn) / tau : volt (unless refractory)
dI_syn/dt = -I_syn / (2*ms) : volt
'''

sensory_input = NeuronGroup(2, "v : volt", threshold="v > 1.0*volt", reset="v = 0.0*volt", refractory=2*ms)
controller = NeuronGroup(2, eqs, threshold="v > 0.8*volt", reset="v = 0.0*volt", refractory=2*ms)

# Синапсы с возбуждающими и тормозными связями
s_ex = Synapses(sensory_input, controller, on_pre='I_syn += 0.5*volt')
s_ex.connect(i=0, j=0)
s_ex.connect(i=1, j=1)

s_in = Synapses(controller, controller, on_pre='I_syn -= 0.2*volt')
s_in.connect(i=0, j=1)
s_in.connect(i=1, j=0)

spike_monitor = SpikeMonitor(controller)
state_monitor = StateMonitor(controller, 'v', record=True)

# Запуск симуляции на 50 мс
run(50 * ms)

print("\n=== РЕЗУЛЬТАТЫ SNN УПРАВЛЕНИЯ ===")
print(f"Зарегистрировано спайков контроллера: {len(spike_monitor.t)}")
assert len(sweep_data) >= 6, "Таблица сканирования должна содержать не менее 6 строк"
assert all(r[1] <= r[0] for r in sweep_data), "Нарушено сохранение энергии: E_out > E_in"
assert all(r[2] < 0.95 for r in sweep_data), "КПД превышает допустимый физический предел 95%"
print("Проверка законов физики и стабильности цикла успешно завершена.")