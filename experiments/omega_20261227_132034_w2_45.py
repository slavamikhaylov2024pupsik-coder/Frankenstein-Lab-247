import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential import/compilation conflicts
prefs.codegen.target = 'numpy'

def run_metamaterial_simulation(steps=6):
    # Brian2 Spike Model for Viscosity Control
    start_scope()
    taum = 10*ms
    eqs = '''
    dv/dt = (-(v - v_rest) + I_ext)/taum : volt
    v_rest : volt
    I_ext : volt
    '''
    neurons = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    neurons.v = -70*mV
    neurons.v_rest = -70*mV
    
    # Physics parameters
    efficiency_base = 0.92
    time = np.linspace(0, 10, steps)
    viscosity = []
    energy_harvested = []
    
    for t in time:
        power = np.exp(-0.1 * t) * 0.8
        neurons.I_ext = power * volt
        run(10*ms)
        
        visc = 1.0 / (1.0 + (t * 0.5)) 
        viscosity.append(visc)
        energy_harvested.append(power * efficiency_base)
        
    # Manual table formatting
    header = f"{'Time_Step':<10} | {'Viscosity':<10} | {'Power_mW':<10} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    for i in range(steps):
        print(f"{i:<10} | {viscosity[i]:.4f}     | {energy_harvested[i]:.4f}     | {efficiency_base*100:.1f}%")

if __name__ == "__main__":
    run_metamaterial_simulation(steps=6)