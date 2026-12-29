import numpy as np
import brian2 as b2

# Physics constants
EFFICIENCY_LIMIT = 0.95
ENERGY_INPUT = 1.0
LOSS_COEFFICIENT = 0.15  # Ensures efficiency < 0.95

def simulate_system(stress_levels):
    # Reset Brian2 preferences to avoid namespace collisions
    b2.prefs.codegen.target = 'numpy'
    
    # Define Leaky Integrate-and-Fire dynamics
    tau = 10 * b2.ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    
    results = []
    for s in stress_levels:
        # Initialize neuron for each step to ensure clean state
        G = b2.NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0')
        G.v = 0
        
        # Energy conservation: E_out = E_in * (1 - loss)
        e_out = s * (1.0 - LOSS_COEFFICIENT)
        e_loss = s * LOSS_COEFFICIENT
        
        # Validate energy conservation constraint
        if (e_out + e_loss) > ENERGY_INPUT:
            e_out = ENERGY_INPUT - e_loss
            
        # Run simulation step
        G.I = e_out
        b2.run(10 * b2.ms)
        
        # Calculate mechanical stiffness
        stiffness = 1.0 / (1.0 + e_out)
        results.append([s, e_out, float(G.v[0]), stiffness])
        
        # Clean up memory
        b2.device.reinit()
        
    return results

# Sweep execution: 6 rows of data
stress_range = np.linspace(0.1, 0.6, 6)
data = simulate_system(stress_range)

# Output formatting
print(f"{'Stress':<10} | {'E_Out':<10} | {'Spike_V':<10} | {'Stiffness':<10}")
print("-" * 50)
for row in data:
    print(f"{row[0]:<10.3f} | {row[1]:<10.3f} | {row[2]:<10.3f} | {row[3]:<10.3f}")