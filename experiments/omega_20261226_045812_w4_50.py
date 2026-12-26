import numpy as np
import brian2
from brian2 import NeuronGroup, run, start_scope, mV, ms, nS, volt, second, amp

def simulate_stability():
    # Constants
    fluences = np.linspace(1e9, 1e17, 6)
    degradation_rate = 0.05
    efficiency_base = 0.85
    
    results = []
    header = ["Fluence", "NV_Density", "Integrity", "Stability"]
    results.append(header)
    
    for f in fluences:
        nv_density = np.log10(f) * 0.1
        efficiency = efficiency_base - (degradation_rate * (np.log10(f)/17))
        stability = efficiency * (1 + (nv_density * 0.02))
        results.append([f"{f:.2e}", f"{nv_density:.4f}", f"{efficiency:.4f}", f"{stability:.4f}"])
    
    for row in results:
        print(f"{row[0]:<15} | {row[1]:<12} | {row[2]:<12} | {row[3]:<12}")

    start_scope()
    eqs = '''
    dv/dt = (-(v - E_L) + I_ext + g_nv * (v_nv - v))/tau : volt
    dI_ext/dt = -I_ext/tau_i : amp
    g_nv : siemens
    E_L = -70*mV : volt
    v_nv = 0*mV : volt
    tau = 20*ms : second
    tau_i = 5*ms : second
    '''
    G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.g_nv = 'np.random.rand() * 10 * nS'
    run(10*ms)

if __name__ == "__main__":
    simulate_stability()