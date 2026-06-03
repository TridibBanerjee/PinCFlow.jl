#!/usr/bin/env zsh
set -euo pipefail

# run_mountain_wave_ems.sh
# Dr. T. Banerjee, banerjee@iau.uni-frankfurt.de
# This script launches the PinCFlow mountain-wave EMS simulation.

# Output and runtime parameters.
tmax=3600
output_interval=60
output="Banerjee_2026_Enufft_MountainWaveEms.h5"

# Atmospheric parameters.
atm_model=pinc
u0=10.0
n0=0.0179

# Topographic parameters.
h0=1000.0
lambda0=10000.0
rlambda=10.0
rh=2.0
wave_modes=4

# Domain parameters.
lx=200000
ly=200000
lz=10000

# Grid parameters.
grid_fac=1
xgrid=$(( grid_fac * lx / 10000 ))
ygrid=$(( grid_fac * ly / 10000 ))
grid=$(( grid_fac * lz / 1000 ))

# MPI layout.
npx=2
npy=2
npz=1

# WKB and EMS parameters.
use_sat=true
sat_threshold=1.0
ems_d=0.02
ems_wp=0.5
ems_ws=0.5
ems_min_a=0.9
ems_max_a=1.0

# Export simulation parameters.
export tmax output_interval output
export atm_model u0 n0
export h0 lambda0 rlambda rh wave_modes
export lx ly lz
export xgrid ygrid grid
export npx npy npz
export use_sat sat_threshold
export ems_d ems_wp ems_ws ems_min_a ems_max_a

# Resolve the repository root.
script_dir="${0:A:h}"
repo_dir="${script_dir:h}"
cd "$repo_dir"

# Resolve Julia's MPI launcher.
mpiexecjl="${mpiexecjl:-}"
if [[ -z "$mpiexecjl" ]]; then
    if command -v mpiexecjl >/dev/null 2>&1; then
        mpiexecjl="$(command -v mpiexecjl)"
    else
        mpiexecjl="$(julia --project=. -e 'using MPI; print(joinpath(dirname(dirname(pathof(MPI))), "bin", "mpiexecjl"))')"
    fi
fi

if [[ ! -x "$mpiexecjl" ]]; then
    echo "mpiexecjl was not found. Set the lowercase mpiexecjl variable to the MPI.jl launcher path." >&2
    exit 1
fi

# Launch the simulation.
nprocs=$(( npx * npy * npz ))

echo "Running mountain-wave EMS with ${nprocs} MPI processes"
echo "Output = ${output}"
echo "Atmosphere model = ${atm_model}"
echo "Wave modes = ${wave_modes}"
echo "EMS amplitude range = [${ems_min_a}, ${ems_max_a}]"

"$mpiexecjl" --project=. -n "$nprocs" julia --project=. scripts/mountain_wave_ems.jl
