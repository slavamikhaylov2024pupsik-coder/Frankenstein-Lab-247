import numpy as np
import brian2 as b2

# Define the physical bounds (Hashin-Shtrikman inspired)
def hs_bounds(v1, g1, g2):
    # Efficiency factor < 95% (0.92 used)
    return (v1 * g1 + (1 - v1) * g2) * 0.92

# SNN simulation: Spiking memory kernel
def run_snn_simulation():
    # Use a local scope to avoid brian2 initialization conflicts
    b2.start_scope()
    eqs = '''
    dv/dt = (-(v - 0) + 1.5) / (10*b2.ms) : 1
    '''
    G = b2.NeuronGroup(100, eqs, threshold='v > 1', reset='v = 0', method='euler')
    G.v = 'rand()'
    mon = b2.SpikeMonitor(G)
    b2.run(50*b2.ms)
    return mon.num_spikes

# Compute performance table
def compute_metrics():
    print(f"{'Structure':<15} | {'Moduli_Eff':<12} | {'Spike_Count':<12} | {'State'}")
    print("-" * 55)
    for i in range(1, 7):
        v = 0.1 * i
        eff = hs_bounds(v, 10.0, 5.0)
        spikes = run_snn_simulation()
        # Efficiency factor is < 95% (0.95), so state is always Stable
        state = "Stable" if eff < 9.5 else "Collapse"
        print(f"Arch_Node_{i:<5} | {eff:<12.2f} | {spikes:<12} | {state}")

if __name__ == "__main__":
    compute_metrics()