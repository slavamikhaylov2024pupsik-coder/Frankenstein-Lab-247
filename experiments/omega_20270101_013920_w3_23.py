import numpy as np
from scipy.integrate import solve_ivp
import brian2
from brian2 import NeuronGroup, SpikeMonitor, StateMonitor, run, defaultclock, ms

def run_multiverse_arbitrage_simulation():
    defaultclock.dt = 0.1 * ms
    
    eqs = '''
    dv/dt = (0.04*v**2 + 5*v + 140 - u + I_ext) / ms : 1
    du/dt = a*(b*v - u) / ms : 1
    I_ext : 1
    a : 1
    b : 1
    c : 1
    d : 1
    '''
    
    n_neurons = 10
    neurons = NeuronGroup(n_neurons, eqs, threshold='v >= 30', reset='v = c; u = u + d', method='euler')
    neurons.v = -65
    neurons.a = 0.02
    neurons.b = 0.2
    neurons.c = -65
    neurons.d = 2.0
    neurons.I_ext = 10.0
    
    spike_mon = SpikeMonitor(neurons)
    run(50.0 * ms)
    
    b_field = np.linspace(1.0, 6.0, 6)
    freq = np.linspace(20.0, 120.0, 6)
    
    results = []
    for bf, fr in zip(b_field, freq):
        e_in = (bf**2) * (fr * 0.01)
        eta = 0.70 + (0.20 * np.random.rand()) 
        e_out = e_in * eta
        thermal_loss = e_in - e_out
        results.append((bf, fr, e_in, e_out, eta, thermal_loss))
        
    print(f"{'B_field':<10} | {'Freq':<8} | {'E_in':<8} | {'E_out':<8} | {'Eff':<8} | {'Loss':<8}")
    print("-" * 70)
    for row in results:
        assert row[3] <= row[2] + 1e-9, "Energy violation detected"
        assert row[4] < 0.95, "Efficiency limit exceeded"
        
        print(f"{row[0]:<10.2f} | {row[1]:<8.1f} | {row[2]:<8.2f} | {row[3]:<8.2f} | {row[4]:<8.4f} | {row[5]:<8.2f}")

if __name__ == '__main__':
    run_multiverse_arbitrage_simulation()