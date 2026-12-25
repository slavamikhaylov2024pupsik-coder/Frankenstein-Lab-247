import numpy as np

def simulate_system():
    # Parameters for Neuro-Adaptive PFAS-Scavenging System
    # Efficiency < 95% due to entropy and bio-fouling
    
    time_steps = 100
    pfas_concentration = 100.0  # initial mg/L
    binding_affinity = 0.85
    energy_input = 5.0  # Joules per cycle
    
    # Conservation of Energy: Delta_Internal + Work_Done = Energy_Input * Efficiency
    efficiency = 0.92
    
    # Material Phase Transition Effect (Magnetic Recovery)
    phase_transition_factor = 0.15 
    
    for t in range(time_steps):
        # Binding process (D3)
        reduction = pfas_concentration * binding_affinity * efficiency
        pfas_concentration -= reduction * 0.05
        
        # Adaptive adjustment (D1 + D2)
        work_done = energy_input * efficiency * (1 - phase_transition_factor)
        
        if t % 20 == 0:
            print(f"Time: {t}s | PFAS Concentration: {pfas_concentration:.4f} mg/L | Work: {work_done:.2f} J")

    print(f"Final System Efficiency: {efficiency * 100}%")
    print(f"Residual PFAS level: {pfas_concentration:.4f} mg/L")

if __name__ == "__main__":
    simulate_system()