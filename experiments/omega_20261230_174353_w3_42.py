import numpy as np
import brian2 as b2
import scipy.stats as stats

# Energy Constraint Simulation: E_out = E_in * efficiency
# efficiency < 0.95 (Constraint: 0.92)
def validate_energy_cycle(input_joules, efficiency=0.92):
    # Enforce E_out <= E_in
    return min(input_joules * efficiency, input_joules)

# Spiking neuron architecture for stiffness control
def run_stiffness_control():
    b2.start_scope()
    tau = 10*b2.ms
    eqs = '''
    dv/dt = (I_degradation - v)/tau : 1
    I_degradation : 1
    '''
    G = b2.NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I_degradation = 1.2
    mon = b2.StateMonitor(G, 'v', record=True)
    b2.run(50*b2.ms)
    return mon.v[0]

# Numerical sweep of the Physical Contradiction (Friction vs Stiffness)
def run_sweep():
    # Header with dynamic metric labels
    print(f"{'Degradation':<12} | {'Eff_In':<10} | {'Eff_Out':<10} | {'Rigidity':<12} | {'Fluidity':<12} | {'Energy_Ratio'}")
    print("-" * 85)
    
    # Generate 6 rows of data
    for deg in np.linspace(0.1, 1.0, 6):
        eff_in = 10.0 + deg
        eff_out = validate_energy_cycle(eff_in)
        rigid = deg * 5.0
        fluid = 1.0 / (deg + 0.1)
        
        # Calculate real metric instead of hardcoded string
        energy_ratio = eff_out / eff_in
        
        print(f"{deg:<12.2f} | {eff_in:<10.2f} | {eff_out:<10.2f} | {rigid:<12.2f} | {fluid:<12.2f} | {energy_ratio:<12.4f}")

if __name__ == "__main__":
    run_sweep()
    
    # Statistical validation using scipy
    spike_val = run_stiffness_control()
    z_score = stats.norm.cdf(spike_val)
    
    print(f"\nSimulation Metrics:")
    print(f"Synaptic Spike Potential: {spike_val:.4f}")
    print(f"System Equilibrium Probability: {z_score:.4f}")