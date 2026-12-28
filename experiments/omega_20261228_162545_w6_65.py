import numpy as np
from brian2 import *

def simulate_neural_oxide_system():
    # Initialize Brian2 simulation environment
    prefs.codegen.target = 'numpy'
    
    nodes = 100
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(nodes, eqs, threshold='v>0.8', reset='v=0', method='euler')
    G.I = 'rand()'
    
    def calc_viscosity(sigma, voltage_signal):
        eff = 0.92
        # Calculate viscosity based on Eyring-like flow model
        eta = (sigma * 1e-20) / (2 * 1.38e-23 * 300 * np.sinh(sigma * 1e-29 / (1.38e-23 * 300)))
        return eta * (1.0 - voltage_signal * 0.05) * eff

    data = []
    for i in range(6):
        stress = 1e6 + i * 1e5
        sig = 0.85 + (i * 0.02)
        v = calc_viscosity(stress, sig)
        data.append([i, stress, sig, v, v*0.92, 0.92])

    header = f"{'ID':<4} {'Stress_Pa':<12} {'Neural_Signal':<15} {'Viscosity_Pa_s':<16} {'Resultant_Visc':<16} {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    for row in data:
        print(f"{row[0]:<4} {row[1]:<12.1e} {row[2]:<15.2f} {row[3]:<16.4e} {row[4]:<16.4e} {row[5]:<10.2f}")

if __name__ == '__main__':
    simulate_neural_oxide_system()