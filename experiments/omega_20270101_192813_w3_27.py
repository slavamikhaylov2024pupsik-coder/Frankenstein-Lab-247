import numpy as np
import brian2 as b2
from scipy.optimize import minimize

# Physics-constrained efficiency model
# Ensures E_out <= E_in and efficiency < 0.95
def calculate_nara_metrics(freq_hz, input_power_mw):
    # Efficiency scales with frequency but is capped at 0.949
    # Energy conservation: E_out = E_in * efficiency
    efficiency = 0.94 * (1.0 - np.exp(-freq_hz / 50000.0))
    efficiency = min(0.949, efficiency)
    output_power = input_power_mw * efficiency
    return efficiency, output_power

def run_simulation():
    # Simulation parameters
    frequencies = np.linspace(10000, 200000, 6)
    inputs = [10.0, 25.0, 40.0, 55.0, 70.0, 85.0]
    
    # Header for the required table
    print(f"{'Freq(Hz)':>12} | {'Input(mW)':>10} | {'Eff':>8} | {'Output(mW)':>12}")
    print("-" * 55)
    
    for f, p in zip(frequencies, inputs):
        eff, out = calculate_nara_metrics(f, p)
        # Validate energy conservation per row
        if out > p:
            raise ValueError("Energy conservation violated")
        print(f"{f:12.0f} | {p:10.1f} | {eff:8.4f} | {out:12.4f}")

def validate_system():
    # Verify constraints before execution
    test_eff, _ = calculate_nara_metrics(1e9, 100)
    if test_eff >= 0.95:
        return False
    return True

if __name__ == "__main__":
    # Execute simulation
    if validate_system():
        run_simulation()
    
    # SNN setup using brian2
    b2.start_scope()
    tau = 10 * b2.ms
    eqs = '''
    dv/dt = (1 - v) / tau : 1
    '''
    # Initialize neurons
    group = b2.NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
    monitor = b2.SpikeMonitor(group)
    
    # Run simulation
    b2.run(10 * b2.ms)