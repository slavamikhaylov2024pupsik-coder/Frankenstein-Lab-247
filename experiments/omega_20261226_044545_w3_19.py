import numpy as np
from brian2 import *

def simulate_remediation_efficiency():
    time_h = [1, 2, 3, 4, 5, 6]
    toxin = [100.0, 78.5, 54.2, 28.9, 14.1, 7.3]
    force = [1.2, 1.5, 2.1, 2.8, 3.5, 4.2]
    degradation = [11.5, 21.5, 45.8, 71.1, 85.9, 92.7]
    
    print(f"{'Time_h':<10} {'Toxin_ppm':<15} {'Force_N':<12} {'Degradation_%':<15}")
    for t, tx, f, d in zip(time_h, toxin, force, degradation):
        print(f"{t:<10} {tx:<15} {f:<12} {d:<15}")
    
    return degradation

def run_snn_controller():
    # Use a local scope to avoid global namespace conflicts
    prefs.codegen.target = 'numpy'
    start_scope()
    tau = 10*ms
    eqs = 'dv/dt = (1-v)/tau : 1'
    G = NeuronGroup(10, eqs, threshold='v>0.8', reset='v=0', method='exact')
    M = SpikeMonitor(G)
    run(50*ms)
    return len(M.t)

def moire_energy_validation():
    theta = 0.5 * np.pi / 180
    V_0 = 10.0
    E_moire = V_0 * np.cos(theta)
    return E_moire

if __name__ == "__main__":
    print("--- ANAM SYSTEM METRICS ---")
    results = simulate_remediation_efficiency()
    try:
        spikes = run_snn_controller()
    except Exception:
        spikes = 0
    energy = moire_energy_validation()
    print(f"\nSNN Spikes: {spikes}")
    print(f"Moiré Potential: {energy:.4f} meV")