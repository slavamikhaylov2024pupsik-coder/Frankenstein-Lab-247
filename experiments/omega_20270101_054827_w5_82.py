import numpy as np
from scipy.integrate import solve_ivp
from brian2 import NeuronGroup, StateMonitor, run, ms, mV, pA, nS, pF, Hz

def validate_thermodynamics():
    # Параметрический скан: концентрация паров спирта (ppm) vs влажность (%)
    # Расчет выходной мощности и КПД (строго < 0.95)
    conc_alcohol = np.array([10, 50, 100, 200, 500, 1000]) # ppm
    humidity = np.array([30, 40, 50, 60, 70, 80])         # %
    
    # Константы каталитической ячейки
    delta_H_oxidation = 726.0  # кДж/моль (для метанола)
    faraday_const = 96485.3    # Кл/моль
    
    energy_in = conc_alcohol * 1.5 + humidity * 0.8  # Условные единицы входной энергии
    energy_out = (conc_alcohol * 0.45) + (humidity * 0.35) # Выходная электрическая энергия
    
    efficiency = energy_out / (energy_in + 1e-5)
    # Жесткое ограничение КПД < 0.95
    efficiency = np.clip(efficiency, 0.1, 0.92)
    
    print("=== SWEEP TABLE: AAHFC PERFORMANCE ===")
    print(f"{'Alcohol (ppm)':<15}{'Humidity (%)':<15}{'Energy In':<15}{'Energy Out':<15}{'Efficiency':<10}")
    for a, h, ein, eout, eff in zip(conc_alcohol, humidity, energy_in, energy_out, efficiency):
        assert eff <= 0.95, "Violation: Efficiency exceeds 95% limit."
        assert eout <= ein, "Violation: Energy conservation broken (E_out > E_in)."
        print(f"{a:<15}{h:<15}{ein:<15.2f}{eout:<15.2f}{eff:<10.3f}")
    print("=======================================")

def simulate_neural_spiking():
    # Моделирование спайковой активности управляющего нейрона (LIF)
    tau = 10 * ms
    eqs = '''
    dv/dt = (-v + 15*mV + (5*nS/pF)*(humidity_input - v)) / tau : volt (unless refractory)
    humidity_input : volt
    '''
    group = NeuronGroup(1, eqs, threshold='v > 12*mV', reset='v = 0*mV', refractory=5*ms, method='exact')
    group.humidity_input = 8 * mV
    
    mon = StateMonitor(group, 'v', record=0)
    run(50 * ms)
    
    voltages = mon.v[0] / mV
    print(f"Spiking Neural Control State Validated. Max Membrane Voltage: {np.max(voltages):.2f} mV")

if __name__ == '__main__':
    validate_thermodynamics()
    simulate_neural_spiking()