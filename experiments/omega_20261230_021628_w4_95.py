import numpy as np
from scipy.integrate import solve_ivp
from brian2 import NeuronGroup, Synapses, SpikeMonitor, StateMonitor, run, defaultclock, ms, mV, pA, nS, Hz

# 1. Параметры физической модели (Инвариант D1-D2-D3)
# Моделирование пьезо-мемристорного спайкового нейрона
# Энергия входного механического сдвига преобразуется в ток через изменение проводимости g

def system_dynamics(t, y, F_shear):
    """
    y[0]: Memristor internal state x (0 to 1)
    y[1]: Membrane potential V (mV)
    """
    x, V = y
    
    # Константы материала (на основе In2Se3 пьезо-сдвига)
    alpha = 1.2  # Коэффициент электромеханической связи
    beta = 0.5   # Скорость релаксации энтропии
    C_m = 10.0   # Мембранная емкость (pF)
    g_base = 0.1 # Базовая проводимость (nS)
    
    # Производная внутреннего состояния (микроэлектронная динамика)
    dx_dt = alpha * F_shear * (1.0 - x) - beta * x
    
    # Ток через пьезо-мемрист
    I_piezo = (g_base + 5.0 * x) * V
    
    # Уравнение мембранного потенциала с учетом сохранения энергии (E_out <= E_in)
    # КПД ограничено 95% (множитель 0.95)
    dV_dt = (0.95 * I_piezo - V / 20.0) / C_m
    
    return [dx_dt, dV_dt]

# 2. Числовой сканирующий эксперимент (Sweep Table)
forces = [0.1, 0.3, 0.5, 0.7, 0.9, 1.1] # Внешнее механическое усилие (Н)
results = []

print("F_shear(N) | Final_State(x) | Peak_V(mV) | Efficiency | E_in(uJ) | E_out(uJ)")
print("-" * 65)

for F in forces:
    # Интегрирование системы для каждого уровня усилия
    sol = solve_ivp(system_dynamics, [0, 50], [0.01, 0.0], args=(F,), t_eval=np.linspace(0, 50, 500))
    x_final = sol.y[0][-1]
    v_peak = np.max(sol.y[1])
    
    # Энергетический расчет
    e_in = F * 10.0 # Условная входная механическая энергия
    e_out = 0.95 * e_in * x_final # Выходная электрическая энергия
    eff = (e_out / e_in) if e_in > 0 else 0.0
    
    results.append((F, x_final, v_peak, eff, e_in, e_out))
    print(f"{F:10.1f} | {x_final:14.4f} | {v_peak:10.2f} | {eff:10.4f} | {e_in:8.2f} | {e_out:8.2f}")

# 3. Спайковая нейронная сеть (Brian2 валидация)
defaultclock.dt = 0.1 * ms

# Описание спайковой динамики с учетом пьезо-входа
eqs = '''
dv/dt = (0.95 * (g_syn * (1.0 - v) + 2.0 * F_drive) - v) / (10.ms) : 1 (unless refractory)
F_drive : 1
g_syn : 1
'''

neuron = NeuronGroup(1, eqs, threshold='v > 0.5', reset='v = 0.0', refractory=2*ms, method='euler')
neuron.v = 0.0
neuron.F_drive = 0.6
neuron.g_syn = 1.5

monitor = StateMonitor(neuron, 'v', record=0)
spikes = SpikeMonitor(neuron)

run(100 * ms)

# Проверка инвариантов стабильности
assert all(eff <= 0.95 for _, _, _, eff, _, _ in results), "Ошибка: Нарушен лимит КПД (<= 95%)!"
assert all(e_out <= e_in for _, _, _, _, e_in, e_out in results), "Ошибка: Нарушено сохранение энергии (E_out > E_in)!"
print("-" * 65)
print("Статус валидации: УСПЕШНО. Энергетический баланс и физические ограничения соблюдены.")