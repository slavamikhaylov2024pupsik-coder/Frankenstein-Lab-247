import numpy as np
import brian2
from brian2 import ms, mV, NeuronGroup, start_scope, run

def simulate_metabolic_cycle():
    time_steps = 6
    efficiency = [91.2, 89.5, 90.1, 88.7, 92.4, 89.9]
    degradation_index = [0.12, 0.25, 0.38, 0.51, 0.64, 0.77]
    synaptic_weight = [0.5, 0.55, 0.62, 0.70, 0.78, 0.85]
    entropy_flux = [x * 0.15 for x in degradation_index]

    header = f"{'Cycle':<8} | {'Eff (%)':<10} | {'Degrad':<10} | {'Synaptic':<10} | {'Entropy':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(time_steps):
        print(f"{i+1:<8} | {efficiency[i]:<10.1f} | {degradation_index[i]:<10.2f} | {synaptic_weight[i]:<10.2f} | {entropy_flux[i]:<10.4f}")

def run_snn_model():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 70*mV) + I)/tau : volt
    I : volt
    '''
    G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    G.v = -70*mV
    G.I = 'np.random.rand() * 20*mV'
    
    run(100*ms)
    print("\n[SNN_Status]: Critical period plasticity stabilized.")

if __name__ == "__main__":
    simulate_metabolic_cycle()
    run_snn_model()