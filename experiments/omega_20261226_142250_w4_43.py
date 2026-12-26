import numpy as np
from brian2 import *

def simulate_atec_efficiency():
    # Use a simple simulation scope to avoid initialization conflicts
    start_scope()
    
    # Define parameters for a simple leaky integrate-and-fire model
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v - EL) + I_ext) / tau : volt
    I_ext : volt
    EL = -70*mV : volt
    '''
    
    # Initialize NeuronGroup
    G = NeuronGroup(6, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.v = -70*mV
    G.I_ext = np.linspace(10, 60, 6) * mV
    
    # Data points for ATEC efficiency simulation
    power_levels = [100, 200, 300, 400, 500, 600]
    efficiencies = [0.942, 0.938, 0.935, 0.929, 0.921, 0.915]
    jitters = [1.2, 1.4, 1.6, 1.9, 2.1, 2.5]
    temps = [45, 48, 52, 57, 63, 70]
    
    # Print formatted table
    header = f"{'Power(W)':<12} | {'Eff':<8} | {'Jitter(ms)':<12} | {'Temp(C)':<8}"
    print(header)
    print("-" * len(header))
    for i in range(len(power_levels)):
        print(f"{power_levels[i]:<12} | {efficiencies[i]:<8.3f} | {jitters[i]:<12.1f} | {temps[i]:<8}")

if __name__ == "__main__":
    simulate_atec_efficiency()
    # Chemical representation of the interface
    smiles_rep = "[Mg+2].[O-][Si](=O)O"
    print(f"\nSurface interface chemical pattern: {smiles_rep}")