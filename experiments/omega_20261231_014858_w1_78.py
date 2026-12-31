import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors

# Avoid Brian2 C++ compilation issues and segfaults by running in pure python mode and mocking scope
import brian2
brian2.prefs.codegen.target = 'numpy'
brian2.prefs.devices.cpp_standalone.openmp_support = False

# Import safely after setting preferences
from brian2 import start_scope, NeuronGroup, SpikeMonitor, run, ms, volt

# 1. Molecular Validation (SMILES of a designed archaeal lipid-SOT interface anchor molecule)
smiles_str = "CCCCCCCCCCCCCCCC(=O)OCC(COP(=O)(O)OCC[N+](C)(C)C)OC(=O)CCCCCCCCCCCCCCC"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp