from latgen.ga.moo.genes import Gene
from latgen.optim.gradient import BEAM_OBSERVABLES

# ga supported observables
OBSERVABLES = (*BEAM_OBSERVABLES, "spot_size", "centroid")

# lattice constraints
ELEMENT_LENGTH = { # m
    Gene.Q: 0.05,
    Gene.B: 0.10,
    Gene.C: 0.05,
}
MIN_DRIFT_LENGTH = 0.1 # m, room between magnets (flanges, diagnostics)
MAX_QUAD_GRADIENT = 20.0 # T/m, typical iron quad (pole tip ~0.3-0.5 T at a 15-25 mm bore radius)
MAX_DIPOLE_FIELD = 1.0 # T, typical iron dipole
MAX_CORRECTOR_FIELD_INTEGRAL = 5e-4 # T m per plane, ie: 0.01 T over 5 cm


# objective constraints
OBJECTIVE_FLOOR = 1e-8 # m, objectives below it count as equal (exit values this small should be mostly numerical noise)
BEAM_SIZE_TOLERANCE = 1e-2 # relative slack on max_beam_size (the optimizer enforces it by a penalty)

# analysis
HV_REFERENCE = 1e-2 # m, fixed hypervolume reference point for every objective, so runs are comparable
