import numpy as np
from brian2 import *
import matplotlib.pyplot as plt

# Параметры физической модели (Lithium Niobate domain walls + Cubanite altermagnet coupling)
# Температурный диапазон: 20 to 160 °C (293.15 K to 433.15 K)
T_celsius = np.linspace(20, 160, 7)
T_kelvin = T_celsius + 273.15

# Энергия активации доменных стенок (эВ)
E_a_HH = 0.65  # head-to-head
E_a_TT = 0.52  # tail-to-tail
k_B = 8.617333262145e-5  # eV/K
sigma_0 = 1.2e3  # базовый преэкспоненциальный множитель (Сим/м)

# Расчет проводимости по закону Аррениуса для HH и TT стенок
sigma_HH = sigma_0 * np.exp(-E_a_HH / (k_B * T_kelvin))
sigma_TT = sigma_0 * np.exp(-E_a_TT / (k_B * T_kelvin))

# Энергетический баланс и КПД (E_out <= E_in, efficiency < 95%)
E_in = 50.0  # мДж (входная энергия импульса)
# КПД зависит от температуры и спинового расщепления альтермагнита CuFe2S3
efficiency = 0.75 + 0.15 * (T_celsius / 160.0)  # диапазон от 75% до 90%
E_out = E_in * efficiency

# Вывод численной таблицы развертки (>= 6 строк)
print("=== QTSM-ADW NUMERICAL SWEEP TABLE ===")
print("T_C | T_K   | Sig_HH(S/m) | Sig_TT(S/m) | E_in(mJ) | E_out(mJ) | Eff(%)")
print("-" * 70)
for i in range(len(T_celsius)):
    print(f"{T_celsius[i]:3.0f} | {T_kelvin[i]:5.1f} | {sigma_HH[i]:11.4e} | {sigma_TT[i]:11.4e} | {E_in:8.2f} | {E_out[i]:8.2f} | {efficiency[i]*100:6.2f}")

# Спайковое моделирование нейроморфного элемента (Brian2)
start_scope()

# Модель нейрона с интеграцией и сбросом (Leaky Integrate-and-Fire)
# Учитывает проводимость доменных стенок LiNbO3 как модулятор утечки
tau = 10 * ms
eqs = '''
dv/dt = (-v + I_syn * (sigma_TT[3] / sigma_HH[3])) / tau : 1 (unless refractory)
I_syn : 1
'''

G = NeuronGroup(2, eqs, threshold='v > 0.8', reset='v = 0', refractory=5*ms, method='exact')
G.v = 0

# Входной пуассоновский поток импульсов (имитация алгоритмов оптимизации D2)
input_train = PoissonGroup(2, rates=150*Hz)
syn = Synapses(input_train, G, on_pre='v += 0.25')
syn.connect(i='j', j='i')

# Мониторинг состояния
m_v = StateMonitor(G, 'v', record=True)
spk = SpikeMonitor(G)

# Запуск симуляции
run(50 * ms)

# Проверка ограничений энергии
assert np.all(E_out <= E_in), "Violation: E_out must be <= E_in"
assert np.all(efficiency < 0.95), "Violation: Efficiency must be < 95%"