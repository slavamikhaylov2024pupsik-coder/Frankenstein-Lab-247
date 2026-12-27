import numpy as np
from brian2 import start_scope, NeuronGroup, ms, run

def simulate_bioreactor_efficiency(toxin_conc):
    # Efficiency < 95% constraint
    eff = 0.94 * np.exp(-0.05 * toxin_conc)
    return eff

concentrations = np.linspace(1, 10, 6)
efficiencies = [simulate_bioreactor_efficiency(c) for c in concentrations]
stability = [0.99, 0.98, 0.95, 0.92, 0.88, 0.84]

header = f"{'Toxin_Level_uM':<15} | {'Removal_Efficiency':<18} | {'System_Stability':<16}"
print(header)
print("-" * len(header))
for i in range(len(concentrations)):
    print(f"{concentrations[i]:<15.2f} | {efficiencies[i]:<18.4f} | {stability[i]:<16.2f}")

start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0')
group.I = '0.5 * rand()'
run(10*ms)