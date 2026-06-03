# mountain_wave_ems.jl
# Dr. T. Banerjee, banerjee@iau.uni-frankfurt.de
# This script defines and runs the PinCFlow mountain-wave EMS simulation.

using Pkg
Pkg.activate("examples")
using HDF5
using MPI
using PinCFlow

# Read a scalar environment value.
function read_env(name::AbstractString, default, parser)
    value = get(ENV, name, "")
    return isempty(value) ? default : parser(value)
end

# Read a Boolean environment value.
function read_env_bool(name::AbstractString, default::Bool)
    value = lowercase(strip(get(ENV, name, "")))
    isempty(value) && return default
    value in ("true", "1", "yes", "on") && return true
    value in ("false", "0", "no", "off") && return false
    error("Environment variable $name must be true/false, 1/0, yes/no, or on/off.")
end

# Read the requested atmosphere model.
function read_atmosphere_model()
    value = lowercase(strip(get(ENV, "atm_model", "pinc")))
    value in ("pinc", "pseudo", "pseudoincompressible") && return :PseudoIncompressible
    value in ("boussi", "boussinesq") && return :Boussinesq
    error("atm_model must be pinc/pseudoincompressible or boussi/boussinesq; got $(repr(value)).")
end

# Return extrema after dropping non-finite values.
function finite_extrema(values)
    finite_values = filter(isfinite, vec(values))
    return isempty(finite_values) ? nothing : extrema(finite_values)
end

# Print a compact final-time diagnostic summary.
function print_summary()
    output_file = get(ENV, "output", "Banerjee_2026_Enufft_MountainWaveEms.h5")
    h5open(output_file, "r") do file
        println()
        println("Mountain-wave EMS summary")
        if haskey(file, "t")
            times = read(file["t"])
            println("final time, ", times[end], " s")
        end
        if haskey(file, "launch_mode_count")
            launch_mode_count = read(file["launch_mode_count"])
            final_mode_count = launch_mode_count[:, :, end]
            println("launch_mode_count range, ", extrema(final_mode_count))
            println("launch_mode_count unique, ", sort(unique(vec(final_mode_count))))
        end
        if haskey(file, "launch_power_fraction")
            launch_power_fraction = read(file["launch_power_fraction"])
            final_power_fraction = launch_power_fraction[:, :, end]
            active_power_fraction = filter(>(0), vec(final_power_fraction))

            if isempty(active_power_fraction)
                println("launch_power_fraction has no positive values")
            else
                println("launch_power_fraction range, ", extrema(active_power_fraction))
                println("launch_power_loss max, ", 1 - minimum(active_power_fraction))
            end
        end
        if haskey(file, "v")
            v = read(file["v"])
            surface_v = v[:, :, 1, end]
            v_range = finite_extrema(surface_v)
            v_range === nothing || println("surface v range, ", v_range)
        end
    end
    return nothing
end

# Write setup scalars and diagnostic topography.
function write_setup(output_file, setup)
    nx_fine = div(setup.xgrid, 2) * Int(round(setup.rlambda)) * (setup.wave_modes - 1)
    ny_fine = div(setup.ygrid, 2) * Int(round(setup.rlambda))
    dx_fine = setup.lx / nx_fine
    dy_fine = setup.ly / ny_fine
    x_fine = collect(LinRange(-setup.lx / 4 + dx_fine / 2, setup.lx / 4 - dx_fine / 2, nx_fine))
    y_fine = collect(LinRange(-setup.ly / 4 + dy_fine / 2, setup.ly / 4 - dy_fine / 2, ny_fine))
    hw = (x, y) -> begin
        r = sqrt(x^2 + y^2)
        if r > setup.mountain_radius
            0.0
        else
            setup.h0 / (2 * setup.wave_modes * (setup.rh + 1)) *
            (1 + cos(2 * pi * r / (setup.rlambda * setup.lambda0)))
        end
    end
    full_topography = (x, y) -> begin
        h_w = hw(x, y)
        h = setup.wave_modes * setup.rh * h_w
        for alpha in 1:setup.wave_modes
            k = 2pi / setup.lambda0 * (alpha - 1)
            l = 2pi / setup.lambda0
            h += h_w * cos(k * x + l * y)
        end
        h
    end
    resolved_topography = [setup.wave_modes * setup.rh * hw(x, y) for x in x_fine, y in y_fine]
    full_topography_grid = [full_topography(x, y) for x in x_fine, y in y_fine]
    h5open(output_file, "r+") do file
        haskey(file, "setup") && delete_object(file, "setup")
        group = create_group(file, "setup")
        write(group, "u0", setup.u0)
        write(group, "h0", setup.h0)
        write(group, "lambda0", setup.lambda0)
        write(group, "rlambda", setup.rlambda)
        write(group, "rh", setup.rh)
        write(group, "wave_modes", setup.wave_modes)
        write(group, "mountain_radius", setup.mountain_radius)
        write(group, "atm_model", string(setup.atm_model))
        write(group, "atm_background", string(setup.atm_background))
        write(group, "n0", setup.n0)
        write(group, "lx", setup.lx)
        write(group, "ly", setup.ly)
        write(group, "lz", setup.lz)
        write(group, "xgrid", setup.xgrid)
        write(group, "ygrid", setup.ygrid)
        write(group, "grid", setup.zgrid)
        ems = create_group(group, "ems")
        write(ems, "use_sat", setup.use_sat)
        write(ems, "sat_trshld", setup.sat_trshld)
        write(ems, "ems_d", setup.ems_d)
        write(ems, "ems_wp", setup.ems_wp)
        write(ems, "ems_ws", setup.ems_ws)
        write(ems, "ems_min_a", setup.ems_min_a)
        write(ems, "ems_max_a", setup.ems_max_a)
        topography = create_group(group, "topography")
        write(topography, "x_fine", x_fine)
        write(topography, "y_fine", y_fine)
        write(topography, "resolved_topography", resolved_topography)
        write(topography, "full_topography", full_topography_grid)
    end
    return nothing
end
# Build all namelists for the mountain-wave EMS run.
function build_namelists()
    u0          = read_env("u0",        10.0,       x -> parse(Float64, x))
    h0          = read_env("h0",        1000.0,     x -> parse(Float64, x))
    lambda0     = read_env("lambda0",   10000.0,    x -> parse(Float64, x))
    rlambda     = read_env("rlambda",   10.0,       x -> parse(Float64, x))
    rh          = read_env("rh",        2.0,        x -> parse(Float64, x))
    wave_modes  = read_env("wave_modes",4,          x -> parse(Int, x))
    n0          = read_env("n0",        0.0179,     x -> parse(Float64, x))
    lx          = read_env("lx",        200000.0,   x -> parse(Float64, x))
    ly          = read_env("ly",        lx,         x -> parse(Float64, x))
    lz          = read_env("lz",        10000.0,    x -> parse(Float64, x))
    atm_model   = read_atmosphere_model()
    xgrid       = read_env("xgrid",     20,         x -> parse(Int, x))
    ygrid       = read_env("ygrid",     20,         x -> parse(Int, x))
    zgrid       = read_env("grid",      10,         x -> parse(Int, x))
    npx         = read_env("npx",       2,          x -> parse(Int, x))
    npy         = read_env("npy",       2,          x -> parse(Int, x))
    npz         = read_env("npz",       1,          x -> parse(Int, x))
    tmax        = read_env("tmax",      3600.0,     x -> parse(Float64, x))
    output_interval = read_env("output_interval", 60.0, x -> parse(Float64, x))
    output_file = get(ENV, "output",    "Banerjee_2026_Enufft_MountainWaveEms.h5")
    use_sat     = read_env_bool("use_sat", true)
    sat_trshld  = read_env("sat_threshold", 1.0, x -> parse(Float64, x))
    ems_d       = read_env("ems_d",     0.02,       x -> parse(Float64, x))
    ems_wp      = read_env("ems_wp",    0.5,        x -> parse(Float64, x))
    ems_ws      = read_env("ems_ws",    0.5,        x -> parse(Float64, x))
    ems_min_a   = read_env("ems_min_a", 0.9,        x -> parse(Float64, x))
    ems_max_a   = read_env("ems_max_a", 1.0,        x -> parse(Float64, x))
    wave_modes >= 2 || error("wave_modes must be at least 2.")
    0.0 <= ems_min_a <= ems_max_a <= 1.0 ||
        error("EMS amplitudes must satisfy 0 <= ems_min_a <= ems_max_a <= 1.")

    mountain_radius = rlambda * lambda0 / 2
    hw = (x, y) -> begin
        r = sqrt(x^2 + y^2)
        r <= mountain_radius ? h0 / (2 * wave_modes * (rh + 1)) *
                               (1 + cos(2 * pi * r / (rlambda * lambda0))) : 0.0
    end
    atm_background = atm_model == :Boussinesq ? :StableStratification : :LapseRates
    atmosphere = if atm_model == :Boussinesq
        AtmosphereNamelist(;
            model = :Boussinesq,
            background = :StableStratification,
            buoyancy_frequency = n0,
            coriolis_frequency = 0.0,
            initial_u = (x, y, z) -> u0,
        )
    else
        AtmosphereNamelist(;
            model = :PseudoIncompressible,
            background = :LapseRates,
            coriolis_frequency = 0.0,
            initial_u = (x, y, z) -> u0,
        )
    end
    domain = DomainNamelist(;
        x_size = xgrid,
        y_size = ygrid,
        z_size = zgrid,
        lx,
        ly,
        lz,
        npx,
        npy,
        npz,
    )
    grid = GridNamelist(;
        resolved_topography = (x, y) -> wave_modes * rh * hw(x, y),
        unresolved_topography = (alpha, x, y) -> (
            2pi / lambda0 * (alpha - 1),
            2pi / lambda0,
            hw(x, y),
        ),
    )
    output = OutputNamelist(;
        output_file,
        tmax,
        output_interval,
        output_variables = [:v, :launch_mode_count, :launch_power_fraction],
    )
    wkb = WKBNamelist(;
        wkb_mode = :MultiColumn,
        wave_modes,
        use_saturation = use_sat,
        saturation_threshold = sat_trshld,
        elastic_mode_selection = true,
        minimum_mode_count = 0,
        maximum_mode_count = wave_modes,
        minimum_power_fraction = ems_min_a,
        maximum_power_fraction = ems_max_a,
        elastic_mode_selection_delta = ems_d,
        elastic_mode_selection_participation_weight = ems_wp,
        elastic_mode_selection_similarity_weight = ems_ws,
    )
    setup = (;
        u0,
        h0,
        lambda0,
        rlambda,
        rh,
        wave_modes,
        mountain_radius,
        n0,
        lx,
        ly,
        lz,
        xgrid,
        ygrid,
        zgrid,
        atm_model,
        atm_background,
        use_sat,
        sat_trshld,
        ems_d,
        ems_wp,
        ems_ws,
        ems_min_a,
        ems_max_a,
    )
    return Namelists(; atmosphere, domain, grid, output, wkb), setup
end

# Run the configured simulation and save diagnostics.
function main()
    println("Running mountain-wave EMS test")
    println("Tmax = ",      (read_env("tmax", 3600.0, x -> parse(Float64, x))))
    println("Output = ",     get(ENV, "output", "Banerjee_2026_Enufft_MountainWaveEms.h5"))
    println("Atmosphere model = ", read_atmosphere_model())
    println("N0 = ", read_env("n0", 0.0179, x -> parse(Float64, x)), " s^-1")
    println("Wave modes = ", read_env("wave_modes", 4, x -> parse(Int, x)))
    println("EMS amplitude range = [",
        read_env("ems_min_a", 0.9, x -> parse(Float64, x)),
        ", ",
        read_env("ems_max_a", 1.0, x -> parse(Float64, x)),
        "]",
    )
    println("MPI topology = ", (
        read_env("npx", 2, x -> parse(Int, x)),
        read_env("npy", 2, x -> parse(Int, x)),
        read_env("npz", 1, x -> parse(Int, x)),
    ))

    namelists, setup = build_namelists()
    integrate(namelists)

    if MPI.Comm_rank(MPI.COMM_WORLD) == 0
        write_setup(namelists.output.output_file, setup)
        print_summary()
    end

    return nothing
end

main()
