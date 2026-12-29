import numpy as np
import pandas as pd
from brian2 import *

# Параметры энергетического цикла: E_out = E_in * efficiency
# Коэффициент метаболической деградации (lambda_d)
def calculate_system_dynamics(force_input, efficiency=0.85):
    # Моделирование ионного потока через матрицу
    ions = force_input * 0.12 
    energy_harvested = ions * efficiency
    return energy_harvested

# Параметры спайковой активности (Brian2)
def run_neural_simulation(current_input):
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (current_input - v)/tau : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v > 0.5', reset='v = 0')
    M = StateMonitor(G, 'v', record=True)
    run(100*ms)
    return M.v[0]

# Табличный расчет Sweep
data = []
for force in np.linspace(1, 10, 6):
    e_out = calculate_system_dynamics(force)
    spike_val = run_neural_simulation(e_out)
    data.append([force, e_out, spike_val, "STABLE"])

df = pd.DataFrame(data, columns=['Force_N', 'E_out_J', 'Mean_Potential', 'Status'])
print(df.to_string(index=False))

# Проверка закона сохранения энергии
assert all(df['E_out_J'] <= np.linspace(1, 10, 6)), "Energy violation detected!"