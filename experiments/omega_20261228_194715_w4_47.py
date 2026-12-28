import numpy as np
from brian2 import *

def simulate_degradation_actuator(duration_ms=1000):
    # Brian2 scope management
    start_scope()
    
    # Simulation parameters
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
    G.I = 0.95
    
    # Generate data
    t = np.linspace(0, duration_ms, 100)
    efficiency = 0.94 * np.exp(-t/500)
    rigidity = 1.0 - efficiency
    
    dtype = [('Time_ms', 'f4'), ('Entropy_Rate', 'f4'), ('Rigidity_Modulus', 'f4'), 
             ('Fluidity_Factor', 'f4'), ('Energy_Output', 'f4'), ('System_Stability', 'f4')]
    
    data = np.zeros(100, dtype=dtype)
    data['Time_ms'] = t
    data['Entropy_Rate'] = np.random.normal(0.1, 0.02, 100)
    data['Rigidity_Modulus'] = rigidity
    data['Fluidity_Factor'] = efficiency
    data['Energy_Output'] = efficiency * 0.9
    data['System_Stability'] = 0.93 - (0.01 * t / duration_ms)
    
    return data

# Execute simulation
results = simulate_degradation_actuator()

# Print table
header = f"{'Time_ms':<10} | {'Entropy':<8} | {'Rigidity':<10} | {'Fluidity':<10} | {'Energy':<8} | {'Stability':<10}"
print(header)
print("-" * len(header))
for row in results[:6]:
    print(f"{row[0]:<10.1f} | {row[1]:<8.3f} | {row[2]:<10.3f} | {row[3]:<10.3f} | {row[4]:<8.3f} | {row[5]:<10.3f}")

print("\nSMILES Stabilizer:", "O=C1C=C(O)C2=C(O)C=C(O)C=C2O1")