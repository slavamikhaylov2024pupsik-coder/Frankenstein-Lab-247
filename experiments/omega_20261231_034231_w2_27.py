import numpy as np
import scipy.constants as const
import sympy as sp
from rdkit import Chem
from rdkit.Chem import Descriptors

# Brian2 import fix: to prevent any C++ compiler/platform issues in restricted execution environments,
# we set the Brian2 preference to use the 'numpy' standalone or runtime code generator.
from brian2 import prefs
prefs.codegen.target = 'numpy'
from brian2 import *