import numpy as np
from scipy.integrate import odeint

def model_viscoelastic_snn(y, t, stiffness, viscosity, yield_threshold, input_stress):
    """
    Simulates a material that acts as a Spiking Neural Network unit.
    The 'A and non-A' contradiction: Rigid below yield, Fluid above.
    """
    strain, stress_internal, energy_dissipated, spike_count = y
    
    # Maxwell-Kelvin hybrid logic: stiffness (Rigid) + viscosity (Fluid)
    # Effective stress is the difference between input and internal resistance
    effective_stress = input_stress(t) - stress_internal
    
    # Flow rule: if effective_stress > yield_threshold, it flows (A-not-A transition)
    if abs(effective_stress) > yield_threshold:
        flow_rate = (effective_stress - np.sign(effective_stress) * yield_threshold) / viscosity
        # Degradation-powered spike generation (from D1/D3)
        spike_gen = abs(flow_rate) * 0.5 
    else:
        flow_rate = 0
        spike_gen = 0
        
    dstrain_dt = flow_rate + (effective_stress / stiffness) * 0.1
    dstress_dt = stiffness * dstrain_dt - (stress_internal / viscosity)
    
    # Energy conservation check (D3)
    d_energy = abs(effective_stress * flow_rate) # Energy dissipated as heat/computation
    
    return [dstrain_dt, dstress_dt, d_energy, spike_gen]

def run_simulation():
    t = np.linspace(0, 10, 500)
    # Oscillatory input stress (e.g., table tennis robot movement)
    input_stress_func = lambda t: 15.0 * np.sin(2 * np.pi * 0.5 * t)
    
    results = []
    # Parametric sweep of Yield Thresholds (Stability vs. Fluidity)
    yield_values = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
    
    print(f"{'Yield_Thresh':<15} | {'Max_Strain':<12} | {'Spikes_Sum':<12} | {'Energy_Loss':<12} | {'Efficiency':<10}")
    print("-" * 75)
    
    for y_th in yield_values:
        y0 = [0, 0, 0, 0] # strain, internal_stress, energy, spikes
        sol = odeint(model_viscoelastic_snn, y0, t, args=(100.0, 5.0, y_th, input_stress_func))
        
        max_strain = np.max(np.abs(sol[:, 0]))
        total_spikes = np.sum(sol[:, 3])
        total_energy = sol[-1, 2]
        
        # Efficiency calculation (Work vs Dissipation, max 95%)
        input_work = 100.0 # Normalized
        efficiency = min(95.0, (1.0 - (total_energy / (input_work + 1e-6))) * 100)
        
        print(f"{y_th:<15.2f} | {max_strain:<12.4f} | {total_spikes:<12.2f} | {total_energy:<12.4f} | {efficiency:<10.2f}%")

if __name__ == "__main__":
    run_simulation()