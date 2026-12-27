import numpy as np
from brian2 import start_scope, NeuronGroup

def simulate_asg_efficiency():
    voltages = np.linspace(0.1, 1.0, 6)
    ahc_scaling = 0.85
    strain_factor = 0.92
    
    print(f"{'Voltage (V)':<12} | {'AHC_Cond':<10} | {'Gap_State':<10} | {'Entropy':<10} | {'Efficiency':<10}")
    print("-" * 65)
    
    for v in voltages:
        eff = ahc_scaling * strain_factor * (1 - (0.05 * v))
        gap = "OPEN" if v > 0.5 else "CLOSED"
        print(f"{round(v, 2):<12} | {round(ahc_scaling * v, 3):<10} | {gap:<10} | {round(0.05 * v, 3):<10} | {round(eff, 4):<10}")

def init_snn():
    start_scope()
    eqs = '''
    dv/dt = (0.04*v**2 + 5*v + 140 - u + I)/ms : 1
    du/dt = 0.02*(0.2*v - u)/ms : 1
    I : 1
    '''
    G = NeuronGroup(10, eqs, threshold='v >= 30', reset='v = -65', method='euler')
    return "SNN Initialized for Spintronic Logic"

if __name__ == "__main__":
    simulate_asg_efficiency()
    print("\n" + init_snn())