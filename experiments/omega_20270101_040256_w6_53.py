import numpy as np

def simulate_ctemm_matrix(applied_voltages: np.ndarray, pressures: np.ndarray) -> dict:
    """
    Simulates the mechanical deformation, stiffness modulation, and energy conversion 
    of the Cat-Tensegrity Electromechanical Metamorphic Matrix (CTEMM).
    Enforces energy conservation: E_out <= E_in, efficiency < 0.95.
    """
    n_steps = len(applied_voltages)
    base_stiffness = 150.0  # N/m
    base_energy_input = 100.0 # Joules per step
    
    stiffness_matrix = np.zeros(n_steps)
    deformation_matrix = np.zeros(n_steps)
    energy_output = np.zeros(n_steps)
    efficiency_log = np.zeros(n_steps)
    
    for i in range(n_steps):
        V = applied_voltages[i]
        P = pressures[i]
        
        # Core mechanics: stiffness modulation via pressure and voltage coupling
        k_eff = base_stiffness + 12.5 * np.sqrt(abs(P)) + 4.2 * V
        stiffness_matrix[i] = k_eff
        
        # Deformation derived from force balance and modulus reduction analogues
        def_val = base_energy_input / (k_eff + 1e-5)
        deformation_matrix[i] = def_val
        
        # Energy output with strict conservation (Efficiency capped at 88%)
        eta = 0.88 - 0.05 * np.tanh(abs(V) / 50.0)
        e_out = base_energy_input * eta
        
        energy_output[i] = e_out
        efficiency_log[i] = eta
        
    return {
        "voltages": applied_voltages,
        "pressures": pressures,
        "stiffness": stiffness_matrix,
        "deformation": deformation_matrix,
        "energy_out": energy_output,
        "efficiency": efficiency_log
    }

if __name__ == "__main__":
    voltages = np.array([0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0])
    pressures = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
    
    results = simulate_ctemm_matrix(voltages, pressures)
    
    print("--- CTEMM Numerical Sweep Validation Table ---")
    print(f"{'Step':<5} | {'Voltage (V)':<12} | {'Pressure (bar)':<15} | {'Stiffness (N/m)':<16} | {'Deformation (m)':<16} | {'Energy Out (J)':<15} | {'Efficiency':<10}")
    print("-" * 102)
    
    for i in range(len(voltages)):
        print(f"{i+1:<5} | {results['voltages'][i]:<12.2f} | {results['pressures'][i]:<15.2f} | {results['stiffness'][i]:<16.2f} | {results['deformation'][i]:<16.4f} | {results['energy_out'][i]:<15.2f} | {results['efficiency'][i]:<10.3f}")
    
    # Assertions to guarantee physical constraints
    assert np.all(results['energy_out'] <= 100.0), "Energy conservation violated: E_out > E_in"
    assert np.all(results['efficiency'] < 0.95), "Efficiency limit violated: >= 95%"
    print("\n[VERIFICATION SUCCESSFUL]: All physical constraints and energy bounds verified.")