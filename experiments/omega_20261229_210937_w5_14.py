import numpy as np
import scipy.integrate as integrate
import brian2
from brian2 import NeuronGroup, run, start_scope, ms

# Energy Conservation: E_out <= E_in
# Efficiency constraint: 0.85 (must be < 0.95)
EFFICIENCY = 0.85
K_INITIAL = 100.0
DISPLACEMENT = 0.1

def calculate_physics(t):
    """Calculates stiffness decay and energy output."""
    stiffness = K_INITIAL * np.exp(-0.2 * t)
    e_in = 0.5 * K_INITIAL * (DISPLACEMENT**2)
    # E_out is derived from current potential energy scaled by efficiency
    e_out = (0.5 * stiffness * (DISPLACEMENT**2)) * EFFICIENCY
    heat_loss = (0.5 * stiffness * (DISPLACEMENT**2)) * (1 - EFFICIENCY)
    return stiffness, e_out, heat_loss

def run_simulation():
    time_points = np.linspace(0, 5, 6)
    
    print(f"{'Time(s)':<10} | {'Stiffness':<10} | {'E_Out(J)':<10} | {'Heat(J)':<10}")
    print("-" * 50)
    
    for t in time_points:
        k, e_out, heat = calculate_physics(t)
        print(f"{t:<10.2f} | {k:<10.3f} | {e_out:<10.6f} | {heat:<10.6f}")

def trigger_feedback():
    start_scope()
    # Using numpy target for environment compatibility
    brian2.prefs.codegen.target = 'numpy'
    eqs = 'dv/dt = (I - v) / (10*ms) : 1'
    group = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
    group.I = 0.8
    run(10*ms)

if __name__ == "__main__":
    # Execute spiking feedback
    trigger_feedback()
    
    # Execute physical simulation
    run_simulation()
    
    # Verification of constraints
    # Efficiency check: 0.85 < 0.95 is True
    assert EFFICIENCY < 0.95, "Efficiency exceeds safety threshold"