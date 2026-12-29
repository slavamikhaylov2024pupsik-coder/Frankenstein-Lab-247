import numpy as np
import brian2 as b2
import scipy.constants as const

# Physics constants
SEEBECK_COEFF = 0.00025  # V/K
THERMAL_GRADIENT_BASE = 5.0
EFFICIENCY_LIMIT = 0.94  # Constraint: < 0.95

def calculate_power_output(temp_grad):
    """
    Calculates power output ensuring E_out <= E_in.
    E_in is modeled as thermal flux potential.
    """
    voltage = temp_grad * SEEBECK_COEFF
    resistance = 100.0
    power_out = (voltage**2) / resistance
    energy_in = temp_grad * 0.0001
    
    # Enforce energy conservation and efficiency limit
    efficiency = (power_out / energy_in) if energy_in > 0 else 0
    if efficiency > EFFICIENCY_LIMIT:
        power_out = energy_in * EFFICIENCY_LIMIT
        
    return power_out

def run_adaptation_simulation(steps=6):
    b2.start_scope()
    b2.defaultclock.dt = 1 * b2.ms
    
    tau = 10 * b2.ms
    eqs = '''
    dv/dt = (-(v - ER) + I) / tau : volt
    ER : volt
    I : volt
    '''
    G = b2.NeuronGroup(10, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV', method='euler')
    G.ER = -70 * b2.mV
    
    # Header
    print(f"{'Step':<6} | {'Temp_Grad':<10} | {'Power_uW':<10} | {'Fire_Rate':<10}")
    print("-" * 48)
    
    for i in range(steps):
        grad = THERMAL_GRADIENT_BASE + i
        pwr = calculate_power_output(grad) * 1e6
        
        # Apply current based on thermal gradient
        G.I = (i * 0.5) * b2.mV
        
        mon = b2.SpikeMonitor(G)
        b2.run(50 * b2.ms)
        
        # Calculate firing rate (spikes per second)
        fire_rate = len(mon.t) / 0.05
        
        # Print table rows
        print(f"{i:<6d} | {grad:<10.1f} | {pwr:<10.4f} | {fire_rate:<10.4f}")

if __name__ == "__main__":
    run_adaptation_simulation(steps=6)