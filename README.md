# Mitigating-parameter-non-identifiability-using-the-active-subspace
Sample code to accompany the paper "Mitigating parameter identifiability issues through model calibration on the data-informed active subspace: an example in tumor growth", A.L. Lewis and R.A. Everett, 2027.

Code is included for the 2D toy example that appears in the supplementary material. 

-wrapper_2DToy.m: Wrapper script that does the comparison between active subspace and standard approaches. This script calls each of the following scripts:

-generateData_2DToy.m: Generates synthetic data with additive noise.

-discoverAS_2DToy.m: Computes the C matrix eigendecomposition by estimating gradient vectors via finite differences.

-asCalibration_2DToy.m: Calibrates the model on the active subspace.

-stdCalibration_2DToy.m: Calibrates the model on a subset of parameters aligned with original coordinate directions, or on the full space.
