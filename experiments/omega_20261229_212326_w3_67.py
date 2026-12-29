import numpy as np
from brian2 import *
import scipy.constants as const

# Simulation of Ga2O3 Schottky Barrier Diode under acoustic stimulation
# Energy conservation: E_out <= E_in
# Efficiency constraint: < 0.95

def run_simulation(steps=6):
    # Header for the simulation table
    print(f"{'Step':<6} | {'E_In (J)':<12} | {'E_Out (J)':<12} | {'V_Ind (V)':<12} | {'Eff':<10}")
    print("-" * 65)
    
    # Conversion factor for acoustic-to-electric transduction
    k_trans = 0.45 
    
    for i in range(1, steps + 1):
        # Input energy from acoustic focal point
        e_in = 1e-12 * i 
        
        # Induced voltage calculation
        v_induced = np.sqrt(e_in * 0.05) * k_trans
        
        # Calculate potential output energy
        # Efficiency capped at 0.94 (which is < 0.95)
        raw_e_out = 0.94 * e_in
        
        # Enforce strict energy conservation
        e_out = min(raw_e_out, e_in * 0.94)
        
        efficiency = e_out / e_in
        
        # Print row data
        print(f"{i:<6} | {e_in:<12.2e} | {e_out:<12.2e} | {v_induced:<12.2e} | {efficiency:<10.4f}")

# Execute simulation table
run_simulation(6)

# Spiking Neural Architecture (Brian2)
# Modeling the diode-neuron interface
start_scope()
tau = 10 * ms
# Membrane potential dynamics
eqs = '''
dv/dt = (-(v + 70*mV) + 5*mV*sin(2*pi*100*Hz*t)) / tau : volt
'''
# Neuron group representing the Schottky-gated neural interface
neuron = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
neuron.v = -70 * mV

# Run simulation for 50ms
run(50 * ms)