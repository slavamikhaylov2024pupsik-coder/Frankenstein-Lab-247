import numpy as np
from brian2 import NeuronGroup, ms, mV

def calculate_stability_table():
    cycles = 6
    energy_in = np.random.uniform(1.0, 1.2, cycles)
    efficiency = np.array([0.88, 0.89, 0.87, 0.91, 0.85, 0.90])
    heat_loss = energy_in * (1 - efficiency)
    phase = ["Rigid" if i % 2 == 0 else "Fluid" for i in range(cycles)]
    
    header = f"{'Cycle':<8} | {'Energy_In':<10} | {'Heat_Loss':<10} | {'Efficiency':<10} | {'Phase':<8}"
    print(header)
    print("-" * len(header))
    
    for i in range(cycles):
        print(f"{i+1:<8} | {energy_in[i]:.4f}     | {heat_loss[i]:.4f}     | {efficiency[i]:.2f}       | {phase[i]:<8}")

def run_snn_coupling():
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v - (-70*mV)) + I)/tau : volt
    I : volt
    '''
    group = NeuronGroup(2, eqs, threshold='v > -50*mV', reset='v = -70*mV')
    return "SNN Initialized"

if __name__ == "__main__":
    print("--- PARACONSISTENT_FUSION SYSTEM LOG ---")
    calculate_stability_table()
    print("\n" + run_snn_coupling())