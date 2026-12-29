import numpy as np
from brian2 import *

# Параметры энтропийного цикла
steps = 100
dt = 0.1 * ms
tau = 20 * ms

# Определение нейронной группы для симуляции
eqs = '''
dv/dt = ((-v) / tau) : 1
'''

group = NeuronGroup(5, eqs, method='exact')
group