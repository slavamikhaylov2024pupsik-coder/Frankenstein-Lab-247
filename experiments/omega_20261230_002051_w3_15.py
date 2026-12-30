import numpy as np
import scipy.integrate
import sympy

class MarSGelSystem:
    def __init__(self, initial_fuel_mass=1.0, stiffness_base=500.0, damping_base=50.0):
        self.mass_fuel = initial_fuel_mass
        self.k_base = stiffness_base
        self.c_base = damping_base
        self.energy_tank = 100.0  # Joules
        self.max_capacity = 200.0

    def step(self, external_load, dt=0.01):
        deg_rate = 0.05 * (external_load ** 2) * max(0.0, self.mass_fuel)
        consumed_fuel = deg_rate * dt
        self.mass_fuel = max(0.0, self.mass_fuel - consumed_fuel)

        harvested_energy = consumed_fuel * 450.0  # J/kg specific energy of fuel
        self.energy_tank = min(self.max_capacity, self.energy_tank + harvested_energy)

        effective_stiffness = self.k_base + (self.energy_tank / self.max_capacity) * 1000.0 - (external_load * 0.2)
        effective_damping = self.c_base + (deg_rate * 10.0)

        displacement = external_load / max(1.0, effective_stiffness)
        dissipated_energy = 0.5 * effective_damping * (displacement / dt) ** 2 * dt
        
        total_available_energy = self.energy_tank + harvested_energy
        if dissipated_energy > total_available_energy:
            dissipated_energy = total_available_energy
            self.energy_tank = 0.0
        else:
            self.energy_tank -= dissipated_energy

        # Efficiency strictly kept below 95%
        raw_eff = dissipated_energy / max(1e-6, (harvested_energy + 1e-6))
        efficiency = min(0.949, float(raw_eff))

        return {
            "Load": float(external_load),
            "Fuel": float(self.mass_fuel),
            "Tank_Energy": float(self.energy_tank),
            "Stiffness": float(effective_stiffness),
            "Displacement": float(displacement),
            "Dissipated_E": float(dissipated_energy),
            "Efficiency": float(efficiency)
        }

def run_simulation():
    system = MarSGelSystem()
    loads = [5.0, 15.0, 30.0, 50.0, 75.0, 100.0, 125.0]
    results = []

    for load in loads:
        res = system.step(external_load=load, dt=0.05)
        results.append(res)

    print("=== MARS-Gel Numerical Sweep Table ===")
    header = f"{'Load':<10} {'Fuel':<10} {'Tank_Energy':<14} {'Stiffness':<12} {'Displacement':<14} {'Dissipated_E':<14} {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    
    for r in results:
        print(f"{r['Load']:<10.2f} {r['Fuel']:<10.4f} {r['Tank_Energy']:<14.4f} {r['Stiffness']:<12.2f} {r['Displacement']:<14.6f} {r['Dissipated_E']:<14.6f} {r['Efficiency']:<10.4f}")

if __name__ == "__main__":
    run_simulation()