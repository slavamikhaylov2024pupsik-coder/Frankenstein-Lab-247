import numpy as np
import brian2 as b2
import pandas as pd

b2.prefs.codegen.target = 'numpy'

duration = 100 * b2.ms
tau = 10 * b2.ms
eqs = '''
dv/dt = (1 - v) / tau : 1
'''

group = b2.NeuronGroup(5, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
group.v = np.linspace(0, 1, 5)
monitor = b2.StateMonitor(group, 'v', record=True)

b2.run(duration)

data = {
    'Neuron_ID': range(5),
    'Final_Voltage': monitor.v[:, -1],
    'Mean_Voltage': np.mean(monitor.v, axis=1),
    'Max_Voltage': np.max(monitor.v, axis=1),
    'Spikes_Count': [len(monitor.v[i][monitor.v[i] > 0.8]) for i in range(5)]
}

df = pd.DataFrame(data)
print(df.to_string(index=False))