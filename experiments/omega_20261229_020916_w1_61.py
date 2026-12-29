import numpy as np

def simulate_neuromorphic_glass():
    """
    Simulates the photo-response of a doped glass matrix in a polymer resin.
    Equation for current: I = Phi * (1 - exp(-alpha * d)) * eta
    where:
    Phi = Photon flux
    alpha = Absorption coefficient
    d = Glass thickness
    eta = Quantum efficiency
    """
    
    # Parameters
    photon_flux_range = np.linspace(100, 1000, 6) # photons / (um^2 * s)
    absorption_coeff = 0.85 # um^-1 (transition metal doping)
    thickness = 2.0 # um (dalle de verre layer)
    quantum_efficiency = 0.72 # eta < 1
    capacitance = 1e-12 # 1 pF
    threshold_voltage = 0.05 # 50 mV
    resistance_leak = 1e10 # 10 GOhm
    
    results = []
    
    for phi in photon_flux_range:
        # Photoelectric current (D1/D3 fusion)
        current = phi * (1 - np.exp(-absorption_coeff * thickness)) * quantum_efficiency * 1.602e-19
        
        # Spiking frequency (D2 bio-mimicry)
        # f = 1 / (tau * ln( (I*R) / (I*R - Vth) ))
        # tau = R * C
        v_steady_state = current * resistance_leak
        
        if v_steady_state > threshold_voltage:
            tau = resistance_leak * capacitance
            frequency = 1 / (tau * np.log(v_steady_state / (v_steady_state - threshold_voltage)))
        else:
            frequency = 0.0
            
        # Arbitrage Efficiency (ratio of spike energy to incident photon energy)
        # Simplified as a proxy of system performance
        efficiency = (quantum_efficiency * 0.92) * 100 
        
        results.append({
            "Flux_Photons": round(float(phi), 2),
            "Current_fA": round(float(current * 1e15), 3),
            "Voltage_SS_mV": round(float(v_steady_state * 1000), 2),
            "Spike_Freq_Hz": round(float(frequency), 2),
            "Matrix_Entropy": round(float(1 - quantum_efficiency), 3),
            "System_Efficiency_%": round(float(efficiency), 2)
        })
        
    return results

# Execution
data = simulate_neuromorphic_glass()
print("--- Neuromorphic Dalle de Verre Simulation Table ---")
headers = list(data[0].keys())
print(f"{' | '.join(headers)}")
print("-" * 105)
for row in data:
    print(f"{' | '.join(str(val) for val in row.values())}")