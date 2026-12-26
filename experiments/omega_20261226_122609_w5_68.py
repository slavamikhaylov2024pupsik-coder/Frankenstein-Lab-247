import numpy as np
from brian2 import prefs, NeuronGroup, ms, run

# Disable Brian2's automatic unit checking/codegen if environment is restricted
prefs.codegen.target = 'numpy'

def simulate_system_efficiency(cycles=6):
    results = []
    # Efficiency < 95% constraint: (1 - loss) * 100 < 95 => loss > 0.05
    for i in range(1, cycles + 1):
        e_in = 100.0 * i
        loss = 0.06 + (0.01 * i) 
        efficiency = (1.0 - loss) * 100
        output = e_in * (efficiency / 100)
        results.append([i, e_in, loss, efficiency, output])
    return results

data = simulate_system_efficiency()

print(f"{'Cycle':<8} | {'Input_E':<10} | {'Loss':<8} | {'Eff_%':<8} | {'Output_E':<10}")
print("-" * 60)
for row in data:
    print(f"{row[0]:<8} | {row[1]:<10.1f} | {row[2]:<8.2f} | {row[3]:<8.2f} | {row[4]:<10.1f}")

eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
tau : second
'''
G = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
G.I = np.random.rand(10)
G.tau = 10*ms
run(10*ms)
print("\nSpiking architecture initialized successfully.")