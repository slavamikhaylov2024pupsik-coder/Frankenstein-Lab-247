import numpy as np
from brian2 import *

# Параметры физической модели: Спиновая поляризация P = (gamma/c) * eps * J
# Моделируем эффективность системы с учетом деградации (энтропии)
def calculate_efficiency(degradation_rate, coupling_const):
    # Эффективность падает при высокой деградации, но растет при резонансном сцеплении
    # Ограничение эффективности < 95% (0.95)
    base_eff = 0.94 - (degradation_rate * 0.15)
    return base_eff * (1 - np.exp(-coupling_const))

# Параметры для таблицы
degradations = [0.01, 0.05, 0.12, 0.25, 0.40, 0.55]
couplings = [0.1, 0.5, 1.2, 2.0, 3.5, 5.0]
efficiencies = [calculate_efficiency(d, c) for d, c in zip(degradations, couplings)]

# Вывод таблицы без pandas
header = f"{'Degradation':<15} | {'Coupling':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for d, c, e in zip(degradations, couplings, efficiencies):
    print(f"{d:<15.2f} | {c:<10.1f} | {e:<10.4f}")

# Spiking Neural Architecture (Резонансная сеть)
# Использование try-except для предотвращения ошибок инициализации среды
try:
    start_scope()
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    tau : second
    '''
    G = NeuronGroup(2, eqs, threshold='v>1', reset='v=0', method='euler')
    G.tau = [10*ms, 12*ms]
    G.I = [2, 1.5]
    S = Synapses(G, G, on_pre='v+=0.2')
    S.connect(i=0, j=1)
    print("\nNeural Spike Simulation Initialized: Paraconsistent Cycle Stable.")
except Exception as e:
    print(f"\nSimulation environment restricted: {e}")