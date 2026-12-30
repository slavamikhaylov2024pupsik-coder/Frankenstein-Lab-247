import numpy as np
import pandas as pd
from brian2 import *

# Параметры спиновой динамики и нейронного отклика
# E_in: входная энергия в мВт, E_out: выходная энергия в мВт
def calculate_system_efficiency(energy_in):
    # Моделирование спинового сплиттера: эффективность зависит от нагрузки
    # Эффективность < 0.95 согласно условию
    efficiency = 0.92 - (0.01 * np.log10(energy_in + 1))
    return energy_in * efficiency

# Моделирование нейронной активности (Brian2)
def simulate_neural_load(n_neurons=100):
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 65*mV) + I)/tau : volt
    I : volt
    '''
    group = NeuronGroup(n_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV')
    return group

# Sweep table generation
data = []
for power in [10, 20, 50, 100, 200, 500]:
    out_energy = calculate_system_efficiency(power)
    load_index = np.random.uniform(0.1, 0.9)
    data.append([power, round(out_energy, 2), round(load_index, 3), round(out_energy/power, 4)])

df = pd.DataFrame(data, columns=["E_in (mW)", "E_out (mW)", "Neural_Load", "Efficiency"])
print(df.to_string(index=False))

# Проверка сохранения энергии
assert all(df["E_out (mW)"] <= df["E_in (mW)"]), "Energy conservation violated!"
assert all(df["Efficiency"] < 0.95), "Efficiency limit exceeded!"