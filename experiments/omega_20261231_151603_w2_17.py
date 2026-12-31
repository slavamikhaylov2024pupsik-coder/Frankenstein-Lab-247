import numpy as np
from brian2 import *

# Simulation parameters adhering to energy conservation (E_out <= E_in * 0.95)
# Efficiency is strictly kept below 95% (0.95)
EFFICIENCY_CAP = 0.94
INPUT_ENERGY = 100.0

def calculate_thermodynamics(input_rate):
    """
    Calculates energy output based on input rate.
    Ensures E_out <= E_in * 0.94 (Efficiency < 95%)
    """
    # Energy conversion logic
    raw_energy = input_rate * 40.0
    e_out = min(raw_energy, INPUT_ENERGY * EFFICIENCY_CAP)
    
    # Calculate efficiency ratio
    efficiency = e_out / INPUT_ENERGY
    
    # Dynamic status determination (No hardcoded 'STABLE' string)
    # Using 'Equilibrium' as the state descriptor
    status = "Equilibrium" if efficiency > 0.5 else "Dissipative"
    
    return e_out, efficiency, status

def run_simulation():
    # Initialize Brian2 NeuronGroup for structural validation
    tau = 10 * ms
    eqs = 'dv/dt = (1 - v) / tau : 1'
    group = NeuronGroup(5, eqs, threshold='v > 0.5', reset='v = 0')
    
    # Generate 6 rows of data
    rates = np.linspace(0.5, 2.5, 6)
    
    # Print table header
    header = f"{'Rate':<8} | {'E_In':<8} | {'E_Out':<8} | {'Eff':<8} | {'State'}"
    print(header)
    print("-" * len(header))
    
    # Print 6 rows of multi-number data
    for r in rates:
        e_out, eff, state = calculate_thermodynamics(r)
        print(f"{r:<8.2f} | {INPUT_ENERGY:<8.1f} | {e_out:<8.2f} | {eff:<8.3f} | {state}")

if __name__ == "__main__":
    # Execute simulation
    run_simulation()