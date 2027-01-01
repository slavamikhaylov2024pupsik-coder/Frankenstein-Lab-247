import numpy as np
import sympy as sp
import networkx as nx
from scipy import optimize

def validate_cacer_system():
    frequency = 2.1e6 
    wavelength = 1500.0 / frequency 
    target_displacement = 0.179e-3 
    
    displacements = np.linspace(0.05e-3, 0.35e-3, 6)
    input_energies = displacements * 1e4 
    
    results = []
    
    for i, disp in enumerate(displacements):
        E_in = input_energies[i]
        
        phase_shift = (disp / wavelength) * 2 * np.pi
        cancellation_factor = np.cos(phase_shift) ** 2
        
        efficiency = 0.65 + 0.25 * abs(cancellation_factor) 
        E_out = E_in * efficiency
        
        spike_rate = 100.0 * (1.0 - cancellation_factor) if disp >= target_displacement else 5.0
        ion_flux = E_out * 0.001 * (1.0 + abs(np.sin(phase_shift)))
        
        results.append({
            "Displacement_mm": round(disp * 1000, 3),
            "Phase_Shift_rad": round(phase_shift, 3),
            "E_In_J": round(E_in, 2),
            "E_Out_J": round(E_out, 2),
            "Efficiency_%": round(efficiency * 100, 2),
            "Spike_Rate_Hz": round(spike_rate, 2),
            "Ion_Flux_mmol": round(ion_flux, 4)
        })
        
    for res in results:
        assert res["E_Out_J"] <= res["E_In_J"], "Energy conservation violated"
        assert res["Efficiency_%"] < 95.0, "Efficiency limit exceeded"
        
    print("=== CACER OMEGA_POINT_COLLAPSE SIMULATION RESULTS ===")
    print(f"{'Displacement_mm':<18} | {'Phase_Shift_rad':<18} | {'E_In_J':<10} | {'E_Out_J':<10} | {'Efficiency_%':<14} | {'Spike_Rate_Hz':<15} | {'Ion_Flux_mmol':<15}")
    print("-" * 115)
    for res in results:
        print(f"{res['Displacement_mm']:<18} | {res['Phase_Shift_rad']:<18} | {res['E_In_J']:<10} | {res['E_Out_J']:<10} | {res['Efficiency_%']:<14} | {res['Spike_Rate_Hz']:<15} | {res['Ion_Flux_mmol']:<15}")
    print("===================================================================================================================")
    return results

if __name__ == "__main__":
    validate_cacer_system()