import numpy as np
from brian2 import *

# Константы системы: E_in (входящая энергия), E_loss (диссипация), E_out (полезная работа)
# Условие: E_out = E_in - E_loss, E_loss > 0 (термодинамика)
def simulation_cycle(stress_levels):
    # Параметры SNN для управления адаптацией
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-Vr) + I)/tau : volt
    I : volt
    Vr : volt
    '''
    
    results = []
    for stress in stress_levels:
        # Логика: чем выше стресс, тем выше распад и диссипация энергии
        e_in = 100.0  # arbitrary units
        degradation_rate = 0.02 * stress
        e_loss = (0.1 * stress) + (degradation_rate * 50)
        e_out = e_in - e_loss
        
        efficiency = (e_out / e_in) if e_in > 0 else 0
        results.append([stress, e_in, e_loss, e_out, efficiency])
    
    return np.array(results)

# Sweep table parameters
stress_input = np.linspace(1, 10, 6)
data = simulation_cycle(stress_input)

print("Stress | E_in | E_loss | E_out | Efficiency")
print("-" * 45)
for row in data:
    print(f"{row[0]:6.1f} | {row[1]:4.0f} | {row[2]:6.2f} | {row[3]:5.2f} | {row[4]:.4f}")

# Валидация энергетического баланса
assert np.all(data[:, 4] < 0.95), "Efficiency exceeds theoretical limit"
assert np.all(data[:, 3] <= data[:, 1]), "Energy conservation violation"