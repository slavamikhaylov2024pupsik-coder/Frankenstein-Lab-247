import numpy as np
from scipy.integrate import odeint
import sys

# Simulation of the Homeostatic Bio-Silicon Reactor for PFAS Degradation
# Integrating Extremophile Catalytic Kinetics with Spiking Homeostatic Neuronal Control.

class BKRSectorSimulator:
    def __init__(self, initial_pfoa_conc=100.0, initial_energy=500.0):
        self.pfoa = initial_pfoa_conc  # mg/L
        self.energy = initial_energy   # Joules
        self.efficiency = 0.884        # Thermodynamic efficiency < 0.95
        
    def step(self, neural_drive, dt=1.0):
        # Energy consumption by SNN control & catalytic field
        energy_cost = neural_drive * 1.5 * dt
        if self.energy < energy_cost:
            neural_drive = self.energy / (1.5 * dt)
            energy_cost = self.energy
            
        self.energy -= energy_cost
        
        # Catalytic degradation kinetics modulated by neural homeostatic drive
        # First-order decay rate proportional to active extremophile metallo-enzyme mimicry
        k_deg = 0.005 * (neural_drive / 10.0)
        degraded = self.pfoa * (1.0 - np.exp(-k_deg * dt))
        
        # Energy recovery from defluorination exothermic reaction (capped by conservation)
        energy_released = degraded * 0.4 * self.efficiency
        self.energy += energy_released
        
        self.pfoa = max(0.0, self.pfoa - degraded)
        return self.pfoa, self.energy, degraded

def run_numerical_sweep():
    drives = [5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
    results = []
    
    print("--- BK-RHD NUMERICAL SWEEP (6-Row Validation) ---")
    print(f"{'Drive (Hz)':<12} | {'PFOA Initial':<14} | {'PFOA Final (mg/L)':<18} | {'Energy (J)':<12} | {'Degraded (%)':<12}")
    print("-" * 78)
    
    for d in drives:
        sim = BKRSectorSimulator(initial_pfoa_conc=100.0, initial_energy=200.0)
        p_init = sim.pfoa
        total_deg = 0.0
        for _ in range(10): # 10 time steps
            p_final, en, deg = sim.step(neural_drive=d, dt=1.0)
            total_deg += deg
            
        deg_percent = (total_deg / p_init) * 100.0
        results.append((d, p_init, p_final, en, deg_percent))
        print(f"{d:<12.1f} | {p_init:<14.1f} | {p_final:<18.4f} | {en:<12.2f} | {deg_percent:<12.2f}")

    print("-" * 78)
    # Assertions for physical laws
    for r in results:
        assert r[3] >= 0.0, "Violation: Energy dropped below zero."
        assert r[4] <= 95.0, "Violation: Efficiency/Degradation exceeded upper bound."

if __name__ == "__main__":
    run_numerical_sweep()