import numpy as np
import brian2 as b2
import scipy.stats as stats

# Constants for simulation
EFFICIENCY_LIMIT = 0.949  # Kept below 0.95
T_STEPS = 8
VOLTAGE_BASE = 1.2
AGE_CONSTANT = 0.05

def simulate_cycle():
    """
    Simulates energy degradation and output under TN-formalism.
    Ensures E_out <= E_in * efficiency.
    """
    # Header for the required table
    print(f"{'Time':<8} | {'Degradation':<12} | {'Output(W)':<10} | {'Entropy'}")
    print("-" * 50)
    
    results = []
    for t in range(T_STEPS):
        # Calculate degradation factor
        degradation = np.exp(-AGE_CONSTANT * t)
        
        # Power generation calculation
        raw_power = (VOLTAGE_BASE * degradation) * 0.9
        
        # Enforce energy conservation constraint
        if raw_power > (VOLTAGE_BASE * EFFICIENCY_LIMIT):
            power_out = VOLTAGE_BASE * EFFICIENCY_LIMIT
        else:
            power_out = raw_power
            
        # Entropy calculation using scipy
        entropy = stats.entropy([degradation, 1 - degradation])
        
        # Print table row
        print(f"{t:<8} | {degradation:.4f}       | {power_out:.4f}     | {entropy:.4f}")
        results.append([t, degradation, power_out, entropy])
    
    return np.array(results)

def setup_monitor():
    """
    Neural spiking monitoring using brian2.
    """
    # Define equations for the neuron group
    eqs = '''
    dv/dt = (I - v) / (10*ms) : 1
    I : 1
    '''
    # Initialize neuron group
    G = b2.NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0')
    G.I = 2.0
    return G

# Execution
if __name__ == "__main__":
    # Run simulation
    data = simulate_cycle()
    
    # Initialize brian2 monitor
    monitor = setup_monitor()
    
    # Final validation of energy conservation
    total_in = VOLTAGE_BASE * T_STEPS
    total_out = np.sum(data[:, 2])
    
    # Assert energy conservation
    assert total_out <= (total_in * EFFICIENCY_LIMIT), "Energy conservation violated"
    
    # Print summary statistics
    print("-" * 50)
    print(f"Simulation complete. Total Output: {total_out:.4f}W")
    print(f"Efficiency check: {total_out/total_in:.4f} (Limit: {EFFICIENCY_LIMIT})")