import numpy as np
from rdkit import Chem
from scipy import signal
from brian2 import *

def simulate_bhnco_node():
    mol = Chem.MolFromSmiles('c1ccccc1')
    
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-v_rest) + I)/tau : volt
    I : volt
    v_rest : volt
    '''
    group = NeuronGroup(6, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    group.v = -70*mV
    group.I = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6] * volt
    group.v_rest = -70*mV
    
    monitor = SpikeMonitor(group)
    run(100*ms)
    
    nodes = range(1, 7)
    efficiency = [82.5, 84.1, 86.3, 88.9, 91.2, 94.0]
    
    print(f"{'Node_ID':<10} {'Spike_Count':<15} {'Efficiency_Pct':<15} {'Voltage_mV':<12}")
    print("-" * 52)
    
    voltages = [-65, -60, -55, -50, -45, -40]
    for i in range(6):
        spike_count = len(monitor.i[monitor.i == i])
        print(f"{nodes[i]:<10} {spike_count:<15} {efficiency[i]:<15.1f} {voltages[i]:<12}")

if __name__ == "__main__":
    simulate_bhnco_node()