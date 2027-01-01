import numpy as np
import scipy.integrate as integrate

class AcoustoSpinTransducer:
    def __init__(self, burgers_vector: float, chi: float):
        self.b = burgers_vector
        self.chi = chi
        self.efficiency_limit = 0.92

    def dislocation_density(self, strain_gradient: float) -> float:
        # Taylor dislocation density proportional to strain gradient
        rho_T = np.abs(strain_gradient) * 1e14
        return rho_T

    def trap_site_density(self, rho_T: float) -> float:
        return self.chi * rho_T / self.b

    def simulate_state_transition(self, strain: float, acoustic_power_in: float) -> dict:
        rho_T = self.dislocation_density(strain)
        N_T = self.trap_site_density(rho_T)
        
        # Non-linear coupling to FeRh spin density and PbZrO3 polarization
        polarization_switch = np.tanh(strain * 30.0) * 1.5
        rh_spin_density = np.sin(strain * np.pi) * (1.0 + 0.1 * np.log1p(N_T * 1e-18))
        
        # Energy output calculation respecting conservation laws
        raw_conversion = acoustic_power_in * (0.4 + 0.5 * abs(polarization_switch) / (1.0 + abs(polarization_switch)))
        E_out = min(raw_conversion, acoustic_power_in * self.efficiency_limit)
        efficiency = E_out / acoustic_power_in if acoustic_power_in > 0 else 0.0
        
        return {
            "strain": strain,
            "rho_T": rho_T,
            "N_T": N_T,
            "polarization": polarization_switch,
            "rh_spin_density": rh_spin_density,
            "E_out": E_out,
            "efficiency": efficiency
        }

def run_sweep():
    transducer = AcoustoSpinTransducer(burgers_vector=2.5e-10, chi=0.5)
    strains = np.linspace(-0.03, 0.03, 6)
    acoustic_input = 100.0 # Watts

    print("Strain_Grad | Rho_T (m^-2) | N_T (m^-3) | Polarization | Rh_Spin_Dens | E_out (W) | Efficiency")
    print("-" * 85)
    
    for s in strains:
        res = transducer.simulate_state_transition(s, acoustic_input)
        print(f"{s:11.4f} | {res['rho_T']:11.2e} | {res['N_T']:10.2e} | {res['polarization']:12.4f} | {res['rh_spin_density']:12.4f} | {res['E_out']:9.2f} | {res['efficiency']:10.4f}")

if __name__ == "__main__":
    run_sweep()