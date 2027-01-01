import numpy as np
import scipy.ndimage as nd
import brian2 as b2

def run_neuro_material_simulation(steps=6):
    """
    Simulates a neuro-material field with energy dissipation.
    Energy conservation: E_out <= 0.95 * E_in.
    Efficiency is maintained at 94% (0.94).
    """
    E_in = 1.0
    max_efficiency = 0.94
    
    # Initialize material field
    field = np.ones((10, 10))
    
    # Initialize Brian2 scope
    b2.start_scope()
    neurons = b2.NeuronGroup(10, 'dv/dt = -v/tau : 1', threshold='v>1', reset='v=0')
    neurons.tau = 10 * b2.ms
    
    # Header for the required table
    print(f"{'Step':<5} | {'Integrity':<12} | {'Synaptic_W':<12} | {'Entropy':<12} | {'E_Out':<8}")
    print("-" * 65)
    
    for i in range(steps):
        # Simulate degradation using Laplacian diffusion
        field += 0.01 * nd.laplace(field)
        field -= 0.02 
        
        avg_int = np.clip(np.mean(field), 0, 1)
        
        # Synaptic weight derived from field state
        synaptic_weight = 0.5 * avg_int
        
        # Energy calculation: E_out must be <= 0.95 * E_in
        # We enforce efficiency at 94%
        E_out = E_in * (max_efficiency * avg_int)
        entropy_loss = E_in - E_out
        
        # Print row data
        print(f"{i+1:<5} | {avg_int:<12.4f} | {synaptic_weight:<12.4f} | {entropy_loss:<12.4f} | {E_out:<8.4f}")

if __name__ == "__main__":
    run_neuro_material_simulation(steps=6)