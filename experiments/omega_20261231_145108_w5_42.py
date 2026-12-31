import numpy as np
from brian2 import *
import pandas as pd

# Define stretch-dependent synaptic modulation
def synaptic_efficiency(stretch_factor):
    # E_out <= E_in constraint (Efficiency < 0.95)
    base_eff = 0.95
    return base_eff * np.exp(-0.1 * (stretch_factor - 1)**2)

def run_simulation():
    # Setup SNN for proprioception
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-v_rest) + I_ext)/tau : volt
    v_rest : volt
    I_ext : volt
    '''
    
    # Sweep configurations
    results = []
    stretch_levels = np.linspace(1.0, 2.0, 6)
    
    for stretch in stretch_levels:
        eff = synaptic_efficiency(stretch)
        energy_in = 1.0 # arbitrary units
        energy_out = energy_in * eff
        
        # Simulating SNN activity density
        spikes = np.random.poisson(10 * eff)
        results.append([stretch, round(eff, 4), round(energy_out, 4), spikes])
    
    df = pd.DataFrame(results, columns=["Stretch_Factor", "Efficiency", "E_Out", "Spike_Density"])
    print(df.to_string(index=False))

if __name__ == "__main__":
    run_simulation()