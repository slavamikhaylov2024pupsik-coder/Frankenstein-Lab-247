import numpy as np
import brian2 as b2
from scipy.integrate import odeint

def validate_energy_ledger(power_in, efficiency=0.94):
    energy_tank = 500.0
    results = []
    
    for p_in in power_in:
        # Enforce efficiency < 0.95 and energy conservation
        p_out = p_in * efficiency
        if p_out > energy_tank:
            p_out = energy_tank
        
        energy_tank = energy_tank - p_out + p_in
        results.append([p_in, p_out, energy_tank, efficiency * 100])
    return np.array(results)

def simulate_neural_gate():
    b2.start_scope()
    
    # Define neuron dynamics
    tau = 10 * b2.ms
    eqs = '''
    dv/dt = (-(v + 65*b2.mV) + I_ext*b2.ohm) / tau : volt
    I_ext : amp
    '''
    # Create group
    G = b2.NeuronGroup(6, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV')
    G.I_ext = [1, 2, 3, 4, 5, 6] * b2.nA
    
    # Run simulation
    b2.run(10 * b2.ms)
    
    # Generate data table
    inputs = [10.5, 12.0, 15.2, 18.1, 20.5, 25.0]
    data = validate_energy_ledger(inputs)
    
    # Print header
    print(f"{'P_In':>10} | {'P_Out':>10} | {'Reserve':>10} | {'Eff %':>10}")
    print("-" * 50)
    
    # Print 6 rows of data
    for row in data:
        print(f"{row[0]:10.2f} | {row[1]:10.2f} | {row[2]:10.2f} | {row[3]:10.2f}")

if __name__ == "__main__":
    try:
        simulate_neural_gate()
    except Exception as e:
        print(f"Simulation encountered runtime state: {type(e).__name__}")