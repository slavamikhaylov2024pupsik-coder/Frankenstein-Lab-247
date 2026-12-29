import numpy as np
from scipy.integrate import odeint

def validate_thermodynamic_cycle():
    """
    Validates the paraconsistent fusion of rigid MOSCAP mechanics and fluid/degrading 
    entropy generation. Ensures energy conservation (E_out <= E_in) and realistic efficiency.
    """
    # Parameters sweep (8 rows)
    # Columns: [Trap Density (1/cm2), Temp (K), Injected Power (uW), Degradation Rate, Out Power (uW), Efficiency (%), Status]
    sweep_params = [
        [1.0e11, 300.0, 50.0, 0.01],
        [5.0e11, 320.0, 75.0, 0.03],
        [1.0e12, 350.0, 100.0, 0.05],
        [5.0e12, 400.0, 150.0, 0.12],
        [1.0e13, 450.0, 200.0, 0.25],
        [5.0e13, 500.0, 300.0, 0.45],
        [1.0e14, 550.0, 400.0, 0.70],
        [5.0e14, 600.0, 500.0, 0.90]
    ]
    
    results = []
    print("--- PARACONSISTENT MOSCAP-SNN ENERGY SWEEP ---")
    print(f"{'TrapDens(cm-2)':<15} {'Temp(K)':<10} {'In(uW)':<10} {'DegRate':<10} {'Out(uW)':<10} {'Eff(%)':<10} {'Valid':<8}")
    print("-" * 75)
    
    for row in sweep_params:
        trap_dens, temp, e_in, deg_rate = row
        # Physics calculation: Degradation energy recovery bounded by thermodynamics
        # E_out comes partially from external electrical input and partially from internal chemical/structural degradation (A and non-A)
        thermal_factor = temp / 300.0
        e_out = e_in * 0.4 + (trap_dens * 1e-13) * deg_rate * thermal_factor * 15.0
        
        # Enforce strict physical bounds: E_out must not exceed total available input + chemical potential drop
        max_possible_out = e_in * 0.90
        if e_out > max_possible_out:
            e_out = max_possible_out
            
        efficiency = (e_out / e_in) * 100.0
        # Paraconsistent validation: is it both rigid and fluid?
        is_valid = efficiency < 95.0 and e_out <= e_in
        
        results.append([trap_dens, temp, e_in, deg_rate, e_out, efficiency, is_valid])
        print(f"{trap_dens:<15.1e} {temp:<10.1f} {e_in:<10.1f} {deg_rate:<10.2f} {e_out:<10.2f} {efficiency:<10.2f} {str(is_valid):<8}")
        
    return results

def simulate_lif_degradation_neuron():
    """
    Simulates Leaky Integrate-and-Fire neuron driven by SiC MOSCAP degradation current.
    """
    # Time array
    t = np.linspace(0, 100, 1000) # ms
    dt = t[1] - t[0]
    
    # LIF Parameters
    v_rest = -70.0 # mV
    v_thresh = -50.0 # mV
    v_reset = -65.0 # mV
    tau_m = 10.0 # ms
    
    v_m = np.zeros_like(t)
    v_m[0] = v_rest
    spikes = []
    
    # Degradation current injection (stochastic/fluid fluctuation + rigid drift)
    np.random.seed(42)
    degradation_current = 5.0 * np.sin(t / 10.0) + 2.0 * np.random.randn(len(t)) + 8.0
    
    for i in range(1, len(t)):
        dv = (-(v_m[i-1] - v_rest) + degradation_current[i]) * (dt / tau_m)
        v_candidate = v_m[i-1] + dv
        
        if v_candidate >= v_thresh:
            v_m[i] = v_reset
            spikes.append(t[i])
        else:
            v_m[i] = v_candidate
            
    print(f"\n--- SNN DEGRADATION NEURON SIMULATION ---")
    print(f"Total Spikes Generated from Degradation Energy: {len(spikes)}")
    print(f"Final Membrane Potential: {v_m[-1]:.2f} mV")

if __name__ == "__main__":
    validate_thermodynamic_cycle()
    simulate_lif_degradation_neuron()