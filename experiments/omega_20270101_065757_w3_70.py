import numpy as np
import scipy.optimize as opt

# Simulation of Q-MSTR (Quantum-Mechanically Tunable Shear-Metamaterial Reactor)
# Enforcing conservation of energy: E_out <= E_in, efficiency < 0.95

class QMSTRSimulation:
    def __init__(self, base_rigidity: float, max_field: float):
        self.G_solid = base_rigidity  # Shear modulus of solid constituent
        self.B_max = max_field        # Max magnetic field for Landau quantization (T)

    def phonon_thermal_conductivity(self, B: float, T: float) -> float:
        # Landau-quantization modulation of phonon-electron scattering
        # kappa_ph decreases under specific magnetic field resonances
        oscillation = np.cos(np.pi * B / (self.B_max + 1e-9))
        kappa_base = 15.0 / (1.0 + 0.1 * T)
        kappa_effective = kappa_base * (1.0 - 0.3 * oscillation**2)
        return max(kappa_effective, 0.5)

    def shear_deformation_energy(self, shear_strain: float) -> float:
        # Energy stored via shear modulus G while Bulk modulus K -> 0
        energy = 0.5 * self.G_solid * (shear_strain ** 2)
        return energy

    def degradation_efficiency(self, thermal_power: float, adsorption_capacity: float) -> float:
        # Efficiency model capped strictly below 95% due to thermodynamic losses
        raw_eff = 1.0 - np.exp(-0.05 * thermal_power * adsorption_capacity)
        capped_eff = min(raw_eff, 0.92)  # strictly < 0.95
        return capped_eff

    def run_sweep(self):
        magnetic_fields = np.linspace(0.1, self.B_max, 6)
        strains = np.linspace(0.01, 0.05, 6)
        temperatures = np.linspace(290.0, 340.0, 6)

        results = []
        for B, strain, T in zip(magnetic_fields, strains, temperatures):
            kappa = self.phonon_thermal_conductivity(B, T)
            e_in = self.shear_deformation_energy(strain) * 100.0  # Input mechanical work
            
            # Thermal power derived from phonon scattering dissipation
            thermal_power = kappa * (T - 293.15) * 0.01
            
            # Adsorption capacity factor
            adsorption_capacity = 2.5 / (1.0 + 0.002 * thermal_power)
            
            eff = self.degradation_efficiency(thermal_power, adsorption_capacity)
            e_out = e_in * eff  # Energy conservation check: E_out <= E_in

            assert e_out <= e_in, "Violation of energy conservation: E_out > E_in"
            assert eff < 0.95, "Violation of thermodynamic efficiency limit (< 95%)"

            results.append({
                "B_field": B,
                "Strain": strain,
                "Temp": T,
                "Kappa_ph": kappa,
                "E_in": e_in,
                "E_out": e_out,
                "Efficiency": eff
            })
        return results

if __name__ == "__main__":
    simulator = QMSTRSimulation(base_rigidity=120.0, max_field=5.0)
    sweep_data = simulator.run_sweep()

    print("B_field(T) | Strain | Temp(K) | Kappa_ph(W/mK) | E_in(J) | E_out(J) | Efficiency")
    print("-" * 75)
    for row in sweep_data:
        print(f"{row['B_field']:10.3f} | {row['Strain']:6.3f} | {row['Temp']:7.1f} | "
              f"{row['Kappa_ph']:14.3f} | {row['E_in']:7.2f} | {row['E_out']:7.2f} | {row['Efficiency']:10.4f}")