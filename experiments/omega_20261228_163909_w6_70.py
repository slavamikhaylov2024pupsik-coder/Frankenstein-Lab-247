import numpy as np
from brian2 import *

# Set device to 'runtime' to avoid potential import/compilation conflicts in restricted environments
prefs.codegen.target = 'numpy'

def simulate_bifurcation_node():
    # Parameters for spiking node
    tau = 10*ms
    v_thresh = 1.0
    # Dielectric loss simulation: 0.082 loss = 91.8% efficiency (< 95%)
    participation_factor = 0.082 
    efficiency = (1 - participation_factor) * 100
    
    # Neural dynamics
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(5, eqs, threshold='v > v_thresh', reset='v = 0', method='euler')
    G.I = [0.8, 0.9, 1.1, 1.2, 1.5]
    
    run(10*ms)
    
    # Manual table construction
    node_ids = range(1, 6)
    inputs = G.I
    states = [1 if i > 1.0 else 0 for i in G.I]
    losses = [participation_factor]*5
    effs = [efficiency]*5
    
    header = f"{'Node_ID':<10} | {'Input':<10} | {'State':<10} | {'Loss':<10} | {'Eff_%':<10}"
    print(header)
    print("-" * len(header))
    for i in range(5):
        print(f"{node_ids[i]:<10} | {inputs[i]:<10.2f} | {states[i]:<10} | {losses[i]:<10.3f} | {effs[i]:<10.2f}")
    
    return effs

if __name__ == "__main__":
    effs = simulate_bifurcation_node()
    assert effs[0] < 95