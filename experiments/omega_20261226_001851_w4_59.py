import numpy as np

def simulate_mimicry_efficiency(temperature_k, excitation_intensity):
    # Physics: FePSe3 phase transition logic
    # T_c is critical temperature for antiferromagnetic order
    t_c = 210.0 
    
    # Energy conservation constraint: Efficiency cannot exceed 95%
    # Entropy loss during phase shift
    conversion_loss = 0.08
    
    # Calculate order parameter amplitude (Landau theory approximation)
    if temperature_k < t_c:
        amplitude = np.sqrt(1 - (temperature_k / t_c)**2)
    else:
        amplitude = 0.0
        
    # Effectiveness of mimicry based on excitation
    # D1 (Spectra) + D2 (WAM) synergy
    mimicry_score = (amplitude * 0.7) + (np.tanh(excitation_intensity / 100.0) * 0.25)
    
    # Efficiency check
    efficiency = min(mimicry_score * (1 - conversion_loss), 0.95)
    
    return efficiency

def run_simulation():
    temps = [150, 200, 250]
    excitation = 85.0
    
    print("Simulation of PARM system performance:")
    for t in temps:
        eff = simulate_mimicry_efficiency(t, excitation)
        print(f"Temperature: {t}K | Mimicry Efficiency: {eff:.4f}")

if __name__ == "__main__":
    run_simulation()