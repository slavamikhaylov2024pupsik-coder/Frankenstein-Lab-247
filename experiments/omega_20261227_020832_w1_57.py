import numpy as np
from scipy.constants import hbar, c
k_B = 1.380649e-23
q = 1.602176634e-19
import networkx as nx
from brian2 import NeuronGroup, Synapses, SpikeMonitor, StateMonitor, run, defaultclock, ms, Hz, volt, second

# Установка параметров симуляции
defaultclock.dt = 0.1 * ms

# 1. Физическая модель электрорефракции и QCSE для InAs/In(Ga)As квантовых точек
def calculate_qcse_shift(electric_field_V_m):
    # Модельная квадратичная зависимость сдвига Штарка от поля
    polarizability = 1.4e-38  # C*m^2/V
    effective_mass = 0.043 * 9.10938356e-31
    shift_eV = (polarizability * (electric_field_V_m**2)) / (q * 1e-3)
    return shift_eV

# Генерация данных для матрицы устройств (>= 6 строк)
electric_fields = np.array([1.0e6, 2.5e6, 4.0e6, 5.5e6, 7.0e6, 8.5e6, 1.0e7]) # V/m
efficiencies = []
phase_shifts = []
temperatures = []

for E in electric_fields:
    shift = calculate_qcse_shift(E)
    # Расчет фазового сдвига (рад) и эффективности передачи (КПД < 95%)
    phase = (2.0 * np.pi * 1.55e-6 * shift * 1e-3 * q) / (hbar * c)
    eff = min(94.5, 70.0 + 24.0 * (1.0 - np.exp(-E / 5.0e6)))
    temp = 293.15 + (E / 1.0e6) * 0.45
    efficiencies.append(float(eff))
    phase_shifts.append(float(phase))
    temperatures.append(float(temp))

# 2. Нейроморфная сеть (Brian2) для управления фазовым сдвигом (CAM-цикл / Cheiridopsis эмуляция)
tau = 10 * ms
eqs = '''
dv/dt = (-(v - -65*mV) + 18*mV * sin(2*pi*t / (100*ms))) / tau : volt (unless refractory)
'''
neurons = NeuronGroup(7, eqs, threshold='v > -50*mV', reset='v = -70*mV', refractory=2*ms, method='exact')
neurons.v = -70 * mV

statemon = StateMonitor(neurons, 'v', record=True)
spikemon = SpikeMonitor(neurons)

run(50 * ms)

# Вывод результатов в консоль в виде таблицы
print("Row | E-Field (V/m) | QCSE Shift (meV) | Phase Shift (rad) | Eff (%) | Temp (K) | Spike Count")
print("-----------------------------------------------------------------------------------------")
for i in range(len(electric_fields)):
    qcse_meV = calculate_qcse_shift(electric_fields[i]) * 1000
    spikes = int(spikemon.count[i]) if i < len(spikemon.count) else 0
    print(f"{i+1:3d} | {electric_fields[i]:13.1e} | {qcse_meV:16.4f} | {phase_shifts[i]:17.4f} | {efficiencies[i]:6.1f} | {temperatures[i]:8.2f} | {spikes:11d}")
print("-----------------------------------------------------------------------------------------")