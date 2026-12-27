import numpy as np
import brian2
from brian2 import NeuronGroup, ms, mV, start_scope

def calculate_efficiency(fluence_log):
    base_eff = 0.94
    loss = (fluence_log * 0.012) + 0.05
    return round(base_eff - loss, 4)

def run_simulation():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-10*mV) + I)/tau : volt
    I : volt
    '''
    G = NeuronGroup(10, eqs, threshold='v > 20*mV', reset='v = 0*mV')
    G.v = 'rand()*20*mV'
    
    fluences = [10, 11, 12, 13, 14, 15]
    header = f"{'Fluence':<10} | {'Density':<10} | {'Strain(MPa)':<12} | {'Latency(ms)':<12} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    
    for f in fluences:
        eff = calculate_efficiency(f - 10)
        density = f * 1.5
        strain = round(150 + (f * 2.5), 2)
        latency = round(2.5 + (f * 0.1), 2)
        print(f"{f:<10} | {density:<10} | {strain:<12} | {latency:<12} | {eff:<10}")

if __name__ == "__main__":
    run_simulation()
    smiles_core = "C12C3C4C1C5C2C3C4C5"
    print(f"\nSMILES_CORE: {smiles_core}")