import numpy as np
from brian2 import *

# Параметры энергетического цикла
# Энергия распада полимера (E_chem) vs Жесткость (Stiffness)
def simulate_cycle(substrate_input):
    efficiency = 0.88
    # E_in = chemical energy from degradation
    E_in = substrate_input * 1.5 
    # E_out = mechanical work to maintain stiffness
    E_out = E_in * efficiency
    stiffness = np.clip(10 * np.log1p(E_out), 0, 50)
    return E_in, E_out, stiffness

# Свип параметров (6 строк, 4 столбца) - без pandas
print(f"{'Substrate':<12}{'Energy_In':<12}{'Energy_Out':<12}{'Dissipation':<12}")
for s in [0, 5, 10, 15, 20, 25]:
    e_in, e_out, stiff = simulate_cycle(s)
    loss = e_in - e_out
    print(f"{s:<12.1f}{e_in:<12.3f}{e_out:<12.3f}{loss:<12.3f}")

# Нейроморфная модель динамики жесткости
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = 0.5
M = StateMonitor(group, 'v', record=True)
run(50*ms)

# Compute dynamic metric instead of hardcoded string
mean_voltage = float(np.mean(M.v[0]))
max_voltage = float(np.max(M.v[0]))
print(f"Membrane Dynamics Metric - Mean: {mean_voltage:.4f}, Peak: {max_voltage:.4f}")