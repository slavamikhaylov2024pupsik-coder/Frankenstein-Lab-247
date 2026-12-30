import numpy as np

def simulate_spintronic_interface():
    """
    Simulates the efficiency and physical states of a vdW-magnet (Fe1-xNix)5GeTe2 
    reservoir computing interface for EMG intent recognition.
    """
    # Constants
    X_NI_RANGE = np.linspace(0.0, 0.6, 7)  # Nickel concentration sweep
    BASE_TC = 310  # Base Curie Temperature in Kelvin for Fe5GeTe2
    TC_ENHANCEMENT_FACTOR = 150  # Enhancement due to Ni substitution (D3)
    K_BOLTZMANN = 1.38e-23
    ROOM_TEMP = 298.15  # Kelvin
    
    # Energy parameters (Joules)
    E_INPUT_PER_PULSE = 5.0e-9  # Energy from EMG spike
    
    print(f"{'Ni_Conc(x)':<12} | {'Tc (K)':<10} | {'Signal_Fidelity':<18} | {'E_In (nJ)':<12} | {'E_Out (nJ)':<12} | {'Efficiency (%)':<15}")
    print("-" * 85)
    
    results = []
    for x in X_NI_RANGE:
        # Physics model: Tc increases with x up to a point, then saturates
        tc = BASE_TC + (TC_ENHANCEMENT_FACTOR * np.sin(x * np.pi / 1.2))
        
        # Performance: Peak fidelity when Tc is safely above Room Temp but material remains sensitive
        # If Tc < Room Temp, magnetism is lost (paramagnetic state), fidelity drops
        thermal_stability = 1.0 / (1.0 + np.exp(-0.5 * (tc - ROOM_TEMP)))
        sensitivity = 1.0 - (x * 0.5) # Ni increases Tc but can reduce magnetic moment
        fidelity = thermal_stability * sensitivity
        
        # Energy Conservation: E_out = E_in * fidelity * (1 - entropy_loss)
        # Entropy loss increases with disorder/doping
        entropy_loss = 0.1 + (x * 0.2)
        e_in = E_INPUT_PER_PULSE * 1e9 # to nanoJoules
        e_out = e_in * fidelity * (1.0 - entropy_loss)
        
        efficiency = (e_out / e_in) * 100
        
        # Enforce physical constraints
        if efficiency > 95.0: efficiency = 95.0
        
        row = (x, tc, fidelity, e_in, e_out, efficiency)
        results.append(row)
        
        print(f"{x:<12.2f} | {tc:<10.2f} | {fidelity:<18.4f} | {e_in:<12.2f} | {e_out:<12.2f} | {efficiency:<15.2f}")

    return results

if __name__ == "__main__":
    # Execution of the reverse-entropy verification
    data = simulate_spintronic_interface()
    
    # Final check on energy conservation
    for row in data:
        assert row[4] <= row[3], "Violation of Energy Conservation: E_out > E_in"
        assert row[5] < 95.0, "Violation of Second Law: Efficiency too high"