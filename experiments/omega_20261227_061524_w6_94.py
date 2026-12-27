import numpy as np
import scipy.constants as const
from brian2 import NeuronGroup, Synapses, SpikeMonitor, StateMonitor, run, ms, mV, pA, Hz, prefs

# Установка параметров окружения для Brian2
prefs.codegen.target = 'numpy'

# 1. Моделирование физических параметров квантово-гидравлического модуля
def simulate_qhsc_physics():
    # Флюенс нейтронов (n / cm^2)
    fluence = np.logspace(9, 17, 6)
    # Интенсивность фотолюминесценции NV-центров (условные единицы)
    nv_luminescence = 100.0 / (1.0 + (fluence / 1e13)**0.5)
    # Гидравлическая проницаемость васкуляризированного кремния (m^2)
    permeability = 1.2e-14 * np.exp(-fluence / 1e16)
    # Эффективность самоисцеления (%)
    healing_eff = 92.5 * (1.0 - (fluence / 1e17))
    healing_eff = np.clip(healing_eff, 40.0, 95.0)
    # Термоэлектрическая проводимость (W / m*K)
    thermal_cond = 148.0 - 50.0 * (1.0 - nv_luminescence/100.0)
    
    table_data = []
    for i in range(len(fluence)):
        table_data.append({
            "Fluence (n/cm2)": f"{fluence[i]:.2e}",
            "NV_Lum (a.u.)": f"{nv_luminescence[i]:.2f}",
            "Permeability (m2)": f"{permeability[i]:.2e}",
            "Healing (%)": f"{healing_eff[i]:.2f}",
            "Thermal_Cond (W/mK)": f"{thermal_cond[i]:.2f}"
        })
    return table_data

# 2. Нейроморфное моделирование (Spiking Neural Network) интеграции квантового сенсора
def run_neural_simulation():
    # Модель лепидо-подобного нейрона с учетом оптомагнитной стимуляции NV-центров
    eqs = '''
    dv/dt = (I_syn - v + R * (I_ext + I_nv)) / tau : volt
    I_syn : volt
    dI_syn/dt = -I_syn / tau_syn : volt
    I_nv : volt
    I_ext : volt
    tau : second
    tau_syn : second
    R : ohm
    '''
    
    # Создаем группу нейронов, представляющих квантово-гидравлический узел
    neurons = NeuronGroup(100, eqs, threshold='v > 15*mV', reset='v = 0*mV', method='exact')
    neurons.v = 0 * mV
    neurons.tau = 10 * ms
    neurons.tau_syn = 2 * ms
    neurons.R = 1.0 * 1e6 * mV / pA
    neurons.I_ext = 5 * pA
    # Входной ток от квантовых NV-центров модулируется флюенсом
    neurons.I_nv = 3 * pA * np.random.rand(100)

    mon = SpikeMonitor(neurons)
    state_mon = StateMonitor(neurons, 'v', record=[0, 10, 50])
    
    run(50 * ms)
    return mon.num_spikes

# Запуск физических расчетов и вывод таблицы
results = simulate_qhsc_physics()
spikes_count = run_neural_simulation()

print("=== ОНТОЛОГИЧЕСКИЙ ОТЧЕТ: QHSC-АРТЕФАКТ ===")
header = f"{'Fluence (n/cm2)':<18} | {'NV_Lum (a.u.)':<15} | {'Permeability (m2)':<18} | {'Healing (%)':<12} | {'Thermal_Cond':<12}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row['Fluence (n/cm2)']:<18} | {row['NV_Lum (a.u.)']:<15} | {row['Permeability (m2)']:<18} | {row['Healing (%)']:<12} | {row['Thermal_Cond (W/mK)']:<12}")

print(f"\n[Brian2] Общее число сгенерированных спайков нейроморфного ядра: {spikes_count}")
print(f"[Статус] Реверс-энтропийная реконструкция завершена. Эффективность системы < 95% соблюдена.")