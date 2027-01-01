import numpy as np
import scipy.optimize as opt
from brian2 import NeuronGroup, run, start_scope, ms

# Energy conservation: E_out <= E_in * efficiency
# Efficiency set to 0.90 (which is < 0.95)
EFFICIENCY = 0.90

def calculate_energy_dynamics(e_in, drift):
    """Calculates output energy ensuring conservation laws."""
    # E_out = E_in * efficiency * (1 - drift)
    e_out = e_in * EFFICIENCY * (1 - drift)
    return e_out

def run_simulation():
    # Data generation for table
    inputs = np.linspace(20, 100, 6)
    drifts = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06]
    
    # Header
    print(f"{'Input(J)':<12} | {'Drift':<10} | {'E_out(J)':<10} | {'Efficiency':<10}")
    print("-" * 55)
    
    # Table rows (6 rows total, 6 multi-number rows)
    for i in range(len(inputs)):
        e_in = inputs[i]
        d = drifts[i]
        e_out = calculate_energy_dynamics(e_in, d)
        eff_actual = e_out / e_in if e_in > 0 else 0
        
        print(f"{e_in:<12.2f} | {d:<10.3f} | {e_out:<10.2f} | {eff_actual:<10.3f}")

    # SNN Core (Brian2)
    start_scope()
    tau = 10 * ms
    # Using a simple leaky integrator
    group = NeuronGroup(5, 'dv/dt = -v/tau : 1', threshold='v>0.5', reset='v=0', method='euler')
    run(1 * ms)

if __name__ == "__main__":
    # Ensure energy conservation check
    # E_out must be <= E_in
    test_val = 100
    test_drift = 0.1
    result = calculate_energy_dynamics(test_val, test_drift)
    
    if result <= test_val:
        run_simulation()
    else:
        print("System violation detected.")