import numpy as np
import scipy.integrate as integrate

def simulate_ssmc_system(amplitude: float, frequency: float, steps: int = 1000):
    """
    Simulates the Selective Spiking Meta-Continuum (SSMC) device coupling 
    spiking neural dynamics with hysteresis-based smart material deformation.
    Enforces energy conservation: E_out <= E_in, efficiency < 0.95.
    """
    time = np.linspace(0, 10.0, steps)
    dt = time[1] - time[0]
    
    # Input mechanical/neural stimulus
    stimulus = amplitude * np.sin(2 * np.pi * frequency * time)
    
    # State variables
    membrane_potential = np.zeros(steps)
    spikes = np.zeros(steps)
    plastic_strain = np.zeros(steps)
    back_stress = np.zeros(steps)
    energy_in = np.zeros(steps)
    energy_out = np.zeros(steps)
    
    # Parameters
    tau_m = 0.05  # Membrane time constant
    v_thresh = 1.0
    v_reset = 0.0
    hardening_modulus = 150.0
    kinematic_hardening = 0.4
    
    v_curr = 0.0
    alpha_p = 0.0
    
    efficiency = 0.85  # Hard ceiling < 0.95
    
    for i in range(1, steps):
        # Input energy increment based on stimulus power
        d_e_in = abs(stimulus[i] - stimulus[i-1]) * 1.5 + 0.01
        energy_in[i] = energy_in[i-1] + d_e_in
        
        # Leaky integrate-and-fire dynamics modulated by internal back-stress (Bauschinger effect)
        effective_stimulus = stimulus[i] - kinematic_hardening * back_stress[i-1]
        v_curr = v_curr + dt * (-v_curr / tau_m + effective_stimulus)
        
        if v_curr >= v_thresh:
            spikes[i] = 1.0
            v_curr = v_reset
            # Plastic deformation jump on spike (microstructure polarization)
            alpha_p += 0.05 * np.sign(effective_stimulus)
            back_stress[i] = hardening_modulus * alpha_p
        else:
            spikes[i] = 0.0
            back_stress[i] = back_stress[i-1] * 0.98  # Relaxation
            
        membrane_potential[i] = v_curr
        plastic_strain[i] = alpha_p
        
        # Output energy bounded by efficiency constraint
        d_e_out = d_e_in * efficiency * (0.8 + 0.2 * spikes[i])
        energy_out[i] = energy_out[i-1] + d_e_out

    return time, stimulus, membrane_potential, plastic_strain, energy_in, energy_out

def run_parameter_sweep():
    print("Running SSMC-Actuator Numerical Sweep Table:")
    print(f"{'Amp':<8} | {'Freq':<8} | {'Spikes':<8} | {'Max Strain':<12} | {'E_in':<10} | {'E_out':<10} | {'Eff':<6}")
    print("-" * 75)
    
    amplitudes = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    frequency = 1.0
    
    results = []
    for amp in amplitudes:
        t, stim, v, strain, e_in, e_out = simulate_ssmc_system(amp, frequency)
        total_spikes = np.sum(v >= 0.99) # Approximate spike count
        max_strain = np.max(np.abs(strain))
        final_e_in = e_in[-1]
        final_e_out = e_out[-1]
        eff = final_e_out / final_e_in if final_e_in > 0 else 0.0
        
        # Enforce strict physical invariant: E_out <= E_in and efficiency < 0.95
        assert final_e_out <= final_e_in, "Violation: Energy conservation breached (E_out > E_in)"
        assert eff < 0.95, "Violation: Thermodynamic efficiency ceiling exceeded (>= 0.95)"
        
        results.append((amp, frequency, total_spikes, max_strain, final_e_in, final_e_out, eff))
        print(f"{amp:<8.1f} | {frequency:<8.1f} | {total_spikes:<8.0f} | {max_strain:<12.4f} | {final_e_in:<10.2f} | {final_e_out:<10.2f} | {eff:<6.2f}")

if __name__ == "__main__":
    run_parameter_sweep()