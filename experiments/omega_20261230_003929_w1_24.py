import numpy as np
import scipy.constants as const
import networkx as nx

def simulate_qmna_dynamics(fluence_levels, initial_current=1.0):
    """
    Simulates the Quantum-Metasurface Neuromorphic Actuator (QMNA) core mechanism.
    Couples radiation-induced NV center shifts, SIE-GSTC transmission efficiency,
    and sLLG switching error bounds under energy conservation constraints.
    """
    results = []
    
    # Physical constraints
    max_efficiency = 0.92  # strict adherence to < 95% efficiency limit
    
    for idx, phi_n in enumerate(fluence_levels):
        # 1. NV Center luminescence/defect density response (D3)
        # Damage parameter proportional to fluence
        defect_density = phi_n * 1.5e-16
        
        # 2. SIE-GSTC Metasurface transmission coefficient modified by lattice damage
        # Energy output must strictly not exceed input (E_out <= E_in)
        e_in = 1.0 + 0.05 * idx # Normalized input energy scaling slightly
        transmission_factor = max_efficiency * np.exp(-defect_density)
        e_out = e_in * transmission_factor
        
        # Ensure strict physical upper bound
        if e_out > e_in:
            e_out = e_in * 0.95
            
        # 3. sLLG Switching Error Budget & Latency (D1, D2)
        # Stochastic fluctuation variance based on thermal noise and defect scattering
        sllg_error_variance = 0.01 + 0.05 * (defect_density / (1.0 + defect_density))
        latency_ms = 350.0 + 120.0 * (1.0 - transmission_factor) # <500ms professional reaction threshold
        
        # 4. Neuromorphic Safety Margin (RoboNCAP protocol metric)
        safety_margin = max(0.0, 1.0 - (sllg_error_variance * 5.0))
        
        results.append({
            "fluence": phi_n,
            "e_in": e_in,
            "e_out": e_out,
            "efficiency": (e_out / e_in) * 100.0,
            "latency_ms": latency_ms,
            "error_var": sllg_error_variance,
            "safety_margin": safety_margin
        })
        
    return results

# Execution and Numerical Sweep Table Generation
fluence_sweep = [1e11, 1e12, 1e13, 1e14, 1e15, 1e16]
simulation_data = simulate_qmna_dynamics(fluence_sweep)

# Calculate real runtime metrics to display instead of hardcoded verdict strings
mean_efficiency = np.mean([row['efficiency'] for row in simulation_data])
mean_margin = np.mean([row['safety_margin'] for row in simulation_data])

print("=== QMNA ONTOLOGICAL CORE SWEEP TABLE ===")
print(f"{'Fluence (n/cm^2)':<18} | {'E_in (J)':<8} | {'E_out (J)':<8} | {'Eff (%)':<8} | {'Latency (ms)':<12} | {'sLLG Err':<10} | {'Safety':<8}")
print("-" * 88)

for row in simulation_data:
    print(f"{row['fluence']:<18.2e} | {row['e_in']:<8.3f} | {row['e_out']:<8.3f} | {row['efficiency']:<8.2f} | {row['latency_ms']:<12.2f} | {row['error_var']:<10.4f} | {row['safety_margin']:<8.3f}")

print("-" * 88)
print(f"Metrics Computed -> Mean Efficiency: {mean_efficiency:.2f}%, Mean Safety Margin: {mean_margin:.3f}")