# The HDF5 files: the methods behind the write/read pairs whose generics and docstrings live in the
# core modules, loaded with the HDF5 package (a Julia package extension). HT's extension
# (`ext/GBGHomogeneousTurbulenceHDF5Ext.jl` at HT e11008fb) is merged here for its domain and forcing
# pairs and its trail and checkpoint machinery; its state pair is adapted to the cloud's states and its
# `write_simulation`/`read_simulation`, written for HT's run, are replaced by the cloud's own
# (decision 60). The design is HT's (its decisions 75, 90): the field library's persistence as the
# leaves, nothing derivable stored, every group self-describing (a type tag and a schema version,
# checked on read), the file opened and closed by the caller, the storage backend the reader's.
# Attribute names are ASCII (`kappa`, `lambda_3_w`, `tau_s_w`), the file's names, not the code's.
module GBGCloudPhysicsHDF5Ext

using HDF5
using Random: Xoshiro
using GBGPeriodicFields: write_field, read_field, read_field!, write_points, read_points, write_scheme, read_scheme,
                         adapt, adapt!, npoints, PointSet
using GBGCloudPhysics.SimulationDomain: FixedDomain, TwoThirds, HouLi, PhaseShift, _real_type,
                                        new_vector_field_spectral, new_scalar_field_spectral
import GBGCloudPhysics.SimulationDomain: write_domain, read_domain
using GBGCloudPhysics.Processes: DiffusionalGrowth, KöhlerKelvin, AccommodationCorrection
using GBGCloudPhysics.State: ParcelState, PhaseSample, LangevinState, PhaseParticles, DNSState, ParticleTrail,
                             _empty!, _push!, _capacity
import GBGCloudPhysics.State: write_state, read_state
using GBGCloudPhysics.Forcing: AbstractForcing, DeferredForcing, NoForcing, Linear, ConstantPower, VarianceRescaling,
                               VarianceController, StochasticOU, StochasticOUState, initial_forcing_state
import GBGCloudPhysics.Forcing: write_forcing, read_forcing
using GBGCloudPhysics.Generator: Conditions, ParcelModel, StationaryLangevin, NonstationaryLangevin, DNS,
                                 ConditionalRatesKDE, ConditionalRatesLinear
using GBGCloudPhysics.Propagator: RosenbrockW34, IFHeun, IFEuler, IFLowStorageRK3, IFLowStorageRK4, AB, _steps
using GBGCloudPhysics.Cache: DNSCache
using GBGCloudPhysics.SimulationRun: Simulation, Clock, _assemble
import GBGCloudPhysics.SimulationRun: write_simulation, read_simulation

const SCHEMA_VERSION = 1
const PREFIX = "GBGCloudPhysics."


# ————————————————————————————————————————————————————————————————————————————————————————————————
# Shared validation (HT's): a reader trusts nothing it did not check.

function _require_group(parent, name::AbstractString, who::String)
  haskey(parent, name) || throw(ArgumentError("$who: no object named \"$name\" under the given parent"))
  g = parent[name]
  g isa HDF5.Group || throw(ArgumentError("$who: \"$name\" is a dataset, not a group"))
  return g
end

function _require_tag(g, name::AbstractString, who::String, tag::String)
  a = attrs(g)
  haskey(a, "type") ||
    throw(ArgumentError("$who: group \"$name\" has no `type` attribute: it was not written by this package's writer"))
  a["type"] == PREFIX * tag || throw(ArgumentError("$who: group \"$name\" holds a \"$(a["type"])\", not a \"$PREFIX$tag\""))
  v = Int(a["version"])
  v <= SCHEMA_VERSION ||
    throw(ArgumentError("$who: group \"$name\" declares schema version $v, but this package understands up to " *
                        "$SCHEMA_VERSION: the file was written by a newer version"))
  return a
end

function _tagged_group(parent, name, tag)
  g = create_group(parent, name)
  a = attrs(g)
  a["type"] = PREFIX * tag
  a["version"] = SCHEMA_VERSION
  return g, a
end

const ELEMENT_TYPES = Dict("Float64" => Float64, "Float32" => Float32)

function _element_type(tag::AbstractString, who::String)
  haskey(ELEMENT_TYPES, tag) ||
    throw(ArgumentError("$who: the file records element type \"$tag\", which this package does not build runs on"))
  return ELEMENT_TYPES[tag]
end

# Read a stored field straight into the one the domain built (PF's `read_field!`), the checkpoint's
# context put in front of a refusal.
function _load_field!(dest, g, name::AbstractString, who::String)
  try
    read_field!(dest, g, name)
  catch refusal
    refusal isa ArgumentError || rethrow()
    throw(ArgumentError("$who: the stored field \"$name\" does not fit the domain it is read onto. $(refusal.msg)"))
  end
  return dest
end

# A stored point set moved onto the domain's backend, as a fresh `PointSet` of its element type.
function _points_on_backend(domain::FixedDomain, host_points)
  T = _real_type(domain)
  points = PointSet(domain.array_family{T}(undef, npoints(host_points), 3))
  try
    adapt!(points, host_points)
  catch refusal
    refusal isa ArgumentError || rethrow()
    throw(ArgumentError("the stored positions cannot be moved onto the domain, whose element type is $T. $(refusal.msg)"))
  end
  return points
end

# A stored vector moved onto the domain's backend, refused in another element type.
function _vector_on_backend(domain::FixedDomain, host::Vector, name)
  T = _real_type(domain)
  eltype(host) === T ||
    throw(ArgumentError("the stored $name are in $(eltype(host)), and the domain's element type is $T"))
  values = domain.array_family{T}(undef, length(host))
  copyto!(values, host)
  return values
end

_optional(a, key) = haskey(a, key) ? a[key] : nothing


# ————————————————————————————————————————————————————————————————————————————————————————————————
# The domain (HT's pair): its defining parameters; plans, multipliers and kernels are rebuilt.

_dealiasing_tag(::TwoThirds) = "TwoThirds"
_dealiasing_tag(::HouLi) = "HouLi"
_dealiasing_tag(::PhaseShift) = "PhaseShift"

function write_domain(parent::HDF5.H5DataStore, name::AbstractString, domain::FixedDomain)
  g, a = _tagged_group(parent, name, "FixedDomain")
  a["grid_points_per_axis"] = Int(domain.grid.grid_size[1])
  a["side_length"] = Float64(domain.grid.domain_size[1])
  a["eltype"] = string(_real_type(domain))
  d = domain.dealiasing
  a["dealiasing"] = _dealiasing_tag(d)
  if d isa HouLi
    a["dealiasing_order"] = d.order
    d.strength === nothing || (a["dealiasing_strength"] = d.strength)
    d.materialized && (a["dealiasing_materialized"] = true)
  end
  return g
end

function read_domain(parent::HDF5.H5DataStore, name::AbstractString; array_family = Array)
  g = _require_group(parent, name, "read_domain")
  a = _require_tag(g, name, "read_domain", "FixedDomain")
  tag = a["dealiasing"]
  dealiasing = tag == "TwoThirds" ? TwoThirds() :
               tag == "PhaseShift" ? PhaseShift() :
               tag == "HouLi" ? HouLi(order = Int(a["dealiasing_order"]), strength = _optional(a, "dealiasing_strength"),
                                      materialized = haskey(a, "dealiasing_materialized")) :
               throw(ArgumentError("read_domain: unrecognized dealiasing tag \"$tag\" in group \"$name\""))
  return FixedDomain(; grid_points_per_axis = Int(a["grid_points_per_axis"]), side_length = a["side_length"],
                     element_type = _element_type(a["eltype"], "read_domain"), array_family, dealiasing)
end


# ————————————————————————————————————————————————————————————————————————————————————————————————
# The forcings (HT's pair): a built strategy is its parameters, its band kernel rebuilt by the ordinary
# constructor; a stochastic forcing's process is state and goes with the state. A deferred forcing,
# which HT refuses, is written by the keywords it was named with: the model value of a run without the
# supersaturation holds its supersaturation forcing so, for the run that adds it.

write_forcing(parent::HDF5.H5DataStore, name::AbstractString, ::NoForcing) = first(_tagged_group(parent, name, "NoForcing"))

function _band!(a, forcing)
  a["lowest_shell"] = forcing.lowest_shell
  a["highest_shell"] = forcing.highest_shell
  return a
end

function write_forcing(parent::HDF5.H5DataStore, name::AbstractString, forcing::Linear)
  g, a = _tagged_group(parent, name, "Linear")
  a["rate"] = forcing.rate
  _band!(a, forcing)
  return g
end

function write_forcing(parent::HDF5.H5DataStore, name::AbstractString, forcing::ConstantPower)
  g, a = _tagged_group(parent, name, "ConstantPower")
  a["injection_rate"] = forcing.injection_rate
  _band!(a, forcing)
  return g
end

function write_forcing(parent::HDF5.H5DataStore, name::AbstractString, forcing::VarianceRescaling)
  g, a = _tagged_group(parent, name, "VarianceRescaling")
  a["target"] = forcing.target
  a["over"] = string(forcing.over)
  _band!(a, forcing)
  return g
end

function write_forcing(parent::HDF5.H5DataStore, name::AbstractString, forcing::VarianceController)
  g, a = _tagged_group(parent, name, "VarianceController")
  a["target"] = forcing.target
  a["gain"] = forcing.gain
  a["turnover_time"] = forcing.turnover_time
  a["turnover_time_derived"] = forcing.turnover_time_derived
  _band!(a, forcing)
  return g
end

function write_forcing(parent::HDF5.H5DataStore, name::AbstractString, forcing::StochasticOU)
  g, a = _tagged_group(parent, name, "StochasticOU")
  a["forcing_variance"] = forcing.forcing_variance
  a["correlation_time"] = forcing.correlation_time
  a["seed"] = forcing.seed
  _band!(a, forcing)
  return g
end

const DEFERRED_STRATEGIES = Dict("NoForcing" => NoForcing, "Linear" => Linear, "ConstantPower" => ConstantPower,
                                 "VarianceRescaling" => VarianceRescaling, "VarianceController" => VarianceController,
                                 "StochasticOU" => StochasticOU)

# The keywords in their order, each stated one as an attribute `parameter_<key>`, an omitted one
# (`nothing`) absent; a `Symbol` is written as its name and listed in `symbols`.
function write_forcing(parent::HDF5.H5DataStore, name::AbstractString, forcing::DeferredForcing{F}) where {F}
  g, a = _tagged_group(parent, name, "DeferredForcing")
  strategy = string(nameof(F))
  haskey(DEFERRED_STRATEGIES, strategy) ||
    throw(ArgumentError("write_forcing: a deferred $strategy is not among the forcings this package writes"))
  a["strategy"] = strategy
  parameters = forcing.parameters
  a["keys"] = String[string(k) for k in keys(parameters)]
  symbols = String[string(k) for (k, v) in pairs(parameters) if v isa Symbol]
  isempty(symbols) || (a["symbols"] = symbols)
  for (k, v) in pairs(parameters)
    v === nothing || (a["parameter_$k"] = v isa Symbol ? string(v) : v)
  end
  return g
end

function read_forcing(parent::HDF5.H5DataStore, name::AbstractString, domain::FixedDomain)
  g = _require_group(parent, name, "read_forcing")
  a = attrs(g)
  haskey(a, "type") && startswith(a["type"], PREFIX) ||
    throw(ArgumentError("read_forcing: group \"$name\" was not written by `write_forcing`"))
  tag = a["type"][length(PREFIX)+1:end]
  _require_tag(g, name, "read_forcing", tag)
  tag == "NoForcing" && return NoForcing()
  if tag == "DeferredForcing"
    strategy = a["strategy"]
    haskey(DEFERRED_STRATEGIES, strategy) ||
      throw(ArgumentError("read_forcing: unrecognized deferred strategy \"$strategy\" in group \"$name\""))
    names = Tuple(Symbol.(a["keys"]))
    symbols = Set(haskey(a, "symbols") ? a["symbols"] : String[])
    value(k) = !haskey(a, "parameter_$k") ? nothing :
               string(k) in symbols ? Symbol(a["parameter_$k"]) : a["parameter_$k"]
    return DeferredForcing{DEFERRED_STRATEGIES[strategy]}(NamedTuple{names}(map(value, names)))
  end
  lo, hi = Int(a["lowest_shell"]), a["highest_shell"]
  tag == "Linear" && return Linear(domain; rate = a["rate"], lowest_shell = lo, highest_shell = hi)
  tag == "ConstantPower" && return ConstantPower(domain; injection_rate = a["injection_rate"], lowest_shell = lo,
                                                 highest_shell = hi)
  tag == "VarianceRescaling" && return VarianceRescaling(domain; target = a["target"], over = Symbol(a["over"]),
                                                         lowest_shell = lo, highest_shell = hi)
  # A derived settling time is derived again (HT's rule): a pure function of the stored target, band
  # and box, so the value is the same to the bit and its provenance survives.
  tag == "VarianceController" &&
    return VarianceController(domain; target = a["target"], gain = a["gain"],
                              turnover_time = Bool(a["turnover_time_derived"]) ? nothing : a["turnover_time"],
                              lowest_shell = lo, highest_shell = hi)
  tag == "StochasticOU" &&
    return StochasticOU(domain; forcing_variance = a["forcing_variance"], correlation_time = a["correlation_time"],
                        seed = a["seed"], lowest_shell = lo, highest_shell = hi)
  throw(ArgumentError("read_forcing: unrecognized forcing tag \"$tag\" in group \"$name\""))
end


# ————————————————————————————————————————————————————————————————————————————————————————————————
# The states. Every number in the state's own element type; an absent part (`nothing`) is no object.

function write_state(parent::HDF5.H5DataStore, name::AbstractString, state::ParcelState)
  g, a = _tagged_group(parent, name, "ParcelState")
  for key in (:s_w, :r_w, :r_i, :h, :n_w, :n_i, :u_vert)
    a[string(key)] = getfield(state, key)
  end
  return g
end

function _write_sample(parent, name, sample::PhaseSample)
  g, a = _tagged_group(parent, name, "PhaseSample")
  sample.r === nothing || (g["r"] = sample.r)
  g["fluct_s_w"] = sample.fluct_s_w
  sample.n === nothing || (a["n"] = sample.n)
  return g
end

function write_state(parent::HDF5.H5DataStore, name::AbstractString, state::LangevinState)
  g, a = _tagged_group(parent, name, "LangevinState")
  for key in (:droplets, :ice, :tracers)
    getfield(state, key) === nothing || _write_sample(g, string(key), getfield(state, key))
  end
  a["mean_s_w"], a["h"], a["u_vert"] = state.mean_s_w, state.h, state.u_vert
  return g
end

# HT's forcing-state group: a `StochasticOU`'s process (on its companion grid) and its draw count,
# which with the forcing's seed fixes every later draw.
_write_forcing_state(g, key, ::Nothing) = nothing
function _write_forcing_state(g, key, forcing_state::StochasticOUState)
  sg, a = _tagged_group(g, key, "StochasticOUState")
  a["draws"] = forcing_state.draws
  write_field(sg, "process", forcing_state.process)
  return sg
end

function _write_particles(parent, name, particles::PhaseParticles)
  g, a = _tagged_group(parent, name, "PhaseParticles")
  write_points(g, "positions", particles.positions)
  particles.unwrapped_positions === nothing || write_points(g, "unwrapped_positions", particles.unwrapped_positions)
  particles.r === nothing || (g["r"] = Array(particles.r))
  particles.n === nothing || (a["n"] = particles.n)
  return g
end

function write_state(parent::HDF5.H5DataStore, name::AbstractString, state::DNSState)
  g, a = _tagged_group(parent, name, "DNSState")
  write_field(g, "velocity_spectral", state.velocity_spectral)
  state.fluct_s_w_spectral === nothing || write_field(g, "fluct_s_w_spectral", state.fluct_s_w_spectral)
  _write_forcing_state(g, "velocity_forcing_state", state.velocity_forcing_state)
  _write_forcing_state(g, "supersaturation_forcing_state", state.supersaturation_forcing_state)
  for key in (:droplets, :ice, :tracers)
    getfield(state, key) === nothing || _write_particles(g, string(key), getfield(state, key))
  end
  if state.fluct_s_w_spectral !== nothing
    a["mean_s_w"], a["h"], a["u_vert"] = state.mean_s_w, state.h, state.u_vert
  end
  return g
end

function read_state(parent::HDF5.H5DataStore, name::AbstractString)
  g = _require_group(parent, name, "read_state")
  a = attrs(g)
  tag = haskey(a, "type") ? a["type"] : ""
  if tag == PREFIX * "ParcelState"
    _require_tag(g, name, "read_state", "ParcelState")
    return ParcelState((a[string(key)] for key in (:s_w, :r_w, :r_i, :h, :n_w, :n_i, :u_vert))...)
  elseif tag == PREFIX * "LangevinState"
    _require_tag(g, name, "read_state", "LangevinState")
    sample(key) = haskey(g, key) ? _read_sample(g, key) : nothing
    return LangevinState(sample("droplets"), sample("ice"), sample("tracers"), a["mean_s_w"], a["h"], a["u_vert"])
  elseif tag == PREFIX * "DNSState"
    throw(ArgumentError("read_state: group \"$name\" holds a direct numerical simulation's state, which is read onto " *
                        "a domain: `read_state(parent, name, domain)`"))
  end
  throw(ArgumentError("read_state: group \"$name\" holds no state this package writes"))
end

function _read_sample(g, key)
  sg = _require_group(g, key, "read_state")
  a = _require_tag(sg, key, "read_state", "PhaseSample")
  return PhaseSample(haskey(sg, "r") ? read(sg["r"]) : nothing, read(sg["fluct_s_w"]), _optional(a, "n"))
end

function _read_particles(g, key, domain)
  haskey(g, key) || return nothing
  pg = _require_group(g, key, "read_state")
  a = _require_tag(pg, key, "read_state", "PhaseParticles")
  positions = _points_on_backend(domain, read_points(pg, "positions"))
  unwrapped = haskey(pg, "unwrapped_positions") ? _points_on_backend(domain, read_points(pg, "unwrapped_positions")) : nothing
  r = haskey(pg, "r") ? _vector_on_backend(domain, read(pg["r"]), "radii") : nothing
  return PhaseParticles(positions, r, _optional(a, "n"), unwrapped)
end

# A stored forcing state on the domain's backend, where the fields it forces live (HT's
# `read_state`; `read_field` returns a host field), or `nothing`.
function _read_forcing_state(g, key, domain::FixedDomain)
  haskey(g, key) || return nothing
  sg = g[key]
  a = _require_tag(sg, key, "read_state", "StochasticOUState")
  return StochasticOUState(adapt(domain.array_family, read_field(sg, "process")), Int(a["draws"]))
end

# The parts of a direct numerical simulation's state, its fields and particles on `domain`.
function _read_dns_parts(parent, name, domain)
  g = _require_group(parent, name, "read_state")
  a = _require_tag(g, name, "read_state", "DNSState")
  û = _load_field!(new_vector_field_spectral(domain), g, "velocity_spectral", "read_state")
  φ̂ = haskey(g, "fluct_s_w_spectral") ? _load_field!(new_scalar_field_spectral(domain), g, "fluct_s_w_spectral", "read_state") :
       nothing
  particles = map(key -> _read_particles(g, key, domain), (droplets = "droplets", ice = "ice", tracers = "tracers"))
  means = φ̂ === nothing ? (nothing, nothing, nothing) : (a["mean_s_w"], a["h"], a["u_vert"])
  return g, û, φ̂, particles, means
end

function read_state(parent::HDF5.H5DataStore, name::AbstractString, domain::FixedDomain)
  g, û, φ̂, p, means = _read_dns_parts(parent, name, domain)
  return DNSState(û, φ̂, _read_forcing_state(g, "velocity_forcing_state", domain),
                  _read_forcing_state(g, "supersaturation_forcing_state", domain), p.droplets, p.ice, p.tracers, means...)
end

# The state a restored run continues: its forcing states started on the model's built forcings, on
# the domain's backend, then overwritten in place with the stored process and draw count.
function _restored_dns_state(parent, name, model::DNS)
  domain = model.domain
  g, û, φ̂, p, means = _read_dns_parts(parent, name, domain)
  forcing_state(forcing, field, key) = begin
    started = initial_forcing_state(forcing, field, domain)
    stored = _read_forcing_state(g, key, domain)
    (started === nothing) == (stored === nothing) ||
      throw(ArgumentError("read_simulation: the stored $(key) does not fit the stored model's forcing"))
    stored === nothing && return started
    adapt!(started.process, stored.process)
    started.draws = stored.draws
    started
  end
  vfs = forcing_state(model.velocity_forcing, û, "velocity_forcing_state")
  sfs = φ̂ === nothing ? nothing : forcing_state(model.supersaturation_forcing, φ̂, "supersaturation_forcing_state")
  return DNSState(û, φ̂, vfs, sfs, p.droplets, p.ice, p.tracers, means...)
end


# ————————————————————————————————————————————————————————————————————————————————————————————————
# The conditions: their inputs, rebuilt through the constructor (the coefficients evaluated again from
# the same relations at the same reference state are the same to the bit).

function _write_law(parent, name, law::DiffusionalGrowth)
  g, _ = _tagged_group(parent, name, "DiffusionalGrowth")
  e, k = law.equilibrium_supersaturation, law.accommodation_factor
  if e !== nothing
    e isa KöhlerKelvin || throw(ArgumentError("write_simulation: an equilibrium supersaturation $(typeof(e)) is not one this package writes"))
    _, ea = _tagged_group(g, "equilibrium_supersaturation", "KoehlerKelvin")
    ea["kappa"], ea["r_dry"], ea["r_sigma"] = e.κ, e.r_dry, e.r_σ
  end
  if k !== nothing
    k isa AccommodationCorrection || throw(ArgumentError("write_simulation: an accommodation factor $(typeof(k)) is not one this package writes"))
    _, ka = _tagged_group(g, "accommodation_factor", "AccommodationCorrection")
    ka["r_A_3"] = k.r_A_3
  end
  return g
end
_write_law(parent, name, law) = throw(ArgumentError("write_simulation: a growth law $(typeof(law)) is not one this package writes"))

function _read_law(parent, name)
  g = _require_group(parent, name, "read_simulation")
  _require_tag(g, name, "read_simulation", "DiffusionalGrowth")
  e = if haskey(g, "equilibrium_supersaturation")
    ea = _require_tag(g["equilibrium_supersaturation"], "equilibrium_supersaturation", "read_simulation", "KoehlerKelvin")
    KöhlerKelvin(ea["kappa"], ea["r_dry"], ea["r_sigma"])
  end
  k = if haskey(g, "accommodation_factor")
    ka = _require_tag(g["accommodation_factor"], "accommodation_factor", "read_simulation", "AccommodationCorrection")
    AccommodationCorrection(ka["r_A_3"])
  end
  return DiffusionalGrowth(e, k)
end

const MULTIPLIERS = (:λ_3_w => "lambda_3_w", :λ_3_i => "lambda_3_i", :λ_2_w => "lambda_2_w", :λ_2_i => "lambda_2_i")

function _write_conditions(parent, name, conditions::Conditions)
  g, a = _tagged_group(parent, name, "Conditions")
  a["p_0"], a["T_0"], a["s_w_0"] = conditions.p_0, conditions.T_0, conditions.s_w_0
  for (field, key) in MULTIPLIERS
    a[key] = getfield(conditions, field)
  end
  _write_law(g, "droplet_growth", conditions.droplet_growth)
  _write_law(g, "ice_growth", conditions.ice_growth)
  return g
end

function _read_conditions(parent, name)
  g = _require_group(parent, name, "read_simulation")
  a = _require_tag(g, name, "read_simulation", "Conditions")
  return Conditions(a["p_0"], a["T_0"], a["s_w_0"], _read_law(g, "droplet_growth"), _read_law(g, "ice_growth"),
                    (a[key] for (_, key) in MULTIPLIERS)...)
end


# ————————————————————————————————————————————————————————————————————————————————————————————————
# The models: what each assumes, its parameters and its numerical settings.

_scheme_tag(::RosenbrockW34) = "RosenbrockW34"
_scheme_tag(::IFHeun) = "IFHeun"
_scheme_tag(::IFEuler) = "IFEuler"
_scheme_tag(::IFLowStorageRK3) = "IFLowStorageRK3"
_scheme_tag(::IFLowStorageRK4) = "IFLowStorageRK4"
const SCHEMES = Dict("RosenbrockW34" => RosenbrockW34(), "IFHeun" => IFHeun(), "IFEuler" => IFEuler(),
                     "IFLowStorageRK3" => IFLowStorageRK3(), "IFLowStorageRK4" => IFLowStorageRK4())

function _scheme(tag, who)
  haskey(SCHEMES, tag) || throw(ArgumentError("$who: unrecognized integration scheme \"$tag\""))
  return SCHEMES[tag]
end

function _write_element_type(a, T)
  haskey(ELEMENT_TYPES, string(T)) ||
    throw(ArgumentError("write_simulation: element type $T is not one this package writes"))
  a["element_type"] = string(T)
end

function _write_model(parent, name, model::ParcelModel{<:Any, T}) where {T}
  g, a = _tagged_group(parent, name, "ParcelModel")
  a["integration_scheme"] = _scheme_tag(model.integration_scheme)
  a["reltol"], a["abstol"] = model.reltol, model.abstol
  _write_element_type(a, T)
  return g
end

function _write_model(parent, name, model::StationaryLangevin)
  g, a = _tagged_group(parent, name, "StationaryLangevin")
  a["var_s_w"], a["tau_s_w"], a["dt"] = model.var_s_w, model.τ_s_w, model.dt
  a["integration_scheme"] = _scheme_tag(model.integration_scheme)
  _write_element_type(a, model.element_type)
  return g
end

function _write_model(parent, name, model::NonstationaryLangevin)
  g, a = _tagged_group(parent, name, "NonstationaryLangevin")
  a["tau_s_w"], a["tau_eps_s_w"], a["dt"] = model.τ_s_w, model.τ_ε_s_w, model.dt
  a["integration_scheme"] = _scheme_tag(model.integration_scheme)
  _write_element_type(a, model.element_type)
  closure = model.closure
  if closure isa ConditionalRatesKDE
    a["closure"] = "ConditionalRatesKDE"
    a["closure_bins"], a["closure_query_points"] = closure.bins, closure.query_points
  else
    a["closure"] = "ConditionalRatesLinear"
  end
  return g
end

function _write_model(parent, name, model::DNS)
  g, a = _tagged_group(parent, name, "DNS")
  write_domain(g, "domain", model.domain)
  write_forcing(g, "velocity_forcing", model.velocity_forcing)
  write_forcing(g, "supersaturation_forcing", model.supersaturation_forcing)
  model.k === nothing || (a["k"] = model.k)
  model.ε === nothing || (a["epsilon"] = model.ε)
  model.var_s_w === nothing || (a["var_s_w"] = model.var_s_w)
  a["field_integration_scheme"] = _scheme_tag(model.field_integration_scheme)
  a["cfl"], a["max_dt"] = model.cfl, model.max_dt
  model.particle_integration_scheme isa AB ||
    throw(ArgumentError("write_simulation: a particle scheme $(typeof(model.particle_integration_scheme)) is not one this package writes"))
  a["particle_integration_scheme_steps"] = _steps(model.particle_integration_scheme)
  a["shortened_first_steps"] = model.shortened_first_steps
  write_scheme(g, "interpolation_scheme", model.interpolation_scheme)
  a["traversal_mode"] = string(model.traversal_mode)
  a["unwrapped"] = model.unwrapped
  return g
end

function _read_model(parent, name, array_family)
  g = _require_group(parent, name, "read_simulation")
  a = attrs(g)
  tag = haskey(a, "type") ? a["type"][length(PREFIX)+1:end] : ""
  who = "read_simulation"
  if tag == "ParcelModel"
    _require_tag(g, name, who, tag)
    return ParcelModel(_scheme(a["integration_scheme"], who), a["reltol"], a["abstol"], _element_type(a["element_type"], who))
  elseif tag == "StationaryLangevin"
    _require_tag(g, name, who, tag)
    return StationaryLangevin(a["var_s_w"], a["tau_s_w"], a["dt"], _scheme(a["integration_scheme"], who),
                              _element_type(a["element_type"], who))
  elseif tag == "NonstationaryLangevin"
    _require_tag(g, name, who, tag)
    closure = a["closure"] == "ConditionalRatesKDE" ? ConditionalRatesKDE(Int(a["closure_bins"]), Int(a["closure_query_points"])) :
              a["closure"] == "ConditionalRatesLinear" ? ConditionalRatesLinear() :
              throw(ArgumentError("$who: unrecognized closure \"$(a["closure"])\""))
    return NonstationaryLangevin(a["tau_s_w"], a["tau_eps_s_w"], closure, a["dt"], _scheme(a["integration_scheme"], who),
                                 _element_type(a["element_type"], who))
  elseif tag == "DNS"
    _require_tag(g, name, who, tag)
    domain = read_domain(g, "domain"; array_family)
    return DNS(domain, read_forcing(g, "velocity_forcing", domain), read_forcing(g, "supersaturation_forcing", domain),
               _optional(a, "k"), _optional(a, "epsilon"), _optional(a, "var_s_w"),
               _scheme(a["field_integration_scheme"], who), a["cfl"], a["max_dt"],
               AB(Int(a["particle_integration_scheme_steps"])), Bool(a["shortened_first_steps"]),
               read_scheme(g, "interpolation_scheme"), Symbol(a["traversal_mode"]), Bool(a["unwrapped"]))
  end
  throw(ArgumentError("$who: group \"$name\" holds no model this package writes"))
end


# ————————————————————————————————————————————————————————————————————————————————————————————————
# The trails of a direct numerical simulation (HT's trail group): the samples the next steps
# extrapolate along, oldest first, each value through the field library's point persistence and the
# times as one attribute. The newest is not written: it is the value at the stored positions, which
# the restored run deposits again.

const TRAILS = (velocity_at_droplets = :velocity_at_droplets_trail, velocity_at_ice = :velocity_at_ice_trail,
                velocity_at_tracers = :velocity_at_tracers_trail, s_w_at_droplets = :s_w_at_droplets_trail,
                s_w_at_ice = :s_w_at_ice_trail)

function _write_trail(parent, name, trail::ParticleTrail)
  g, a = _tagged_group(parent, name, "ParticleTrail")
  a["capacity"] = _capacity(trail)
  earlier = [trail[offset] for offset in firstindex(trail):-1]
  a["times"] = Float64[sample.time for sample in earlier]
  for (j, sample) in enumerate(earlier)
    write_points(g, "sample$j", sample.value)
  end
  return g
end

function _write_trails(parent, cache::DNSCache)
  g, _ = _tagged_group(parent, "trails", "Trails")
  for (key, field) in pairs(TRAILS)
    trail = getfield(cache, field)
    trail === nothing || _write_trail(g, string(key), trail)
  end
  return g
end

# Put each stored sample back, oldest first, into the restored run's own trail; the values are moved
# onto its backend by the field library's typed copy, which refuses a mismatch with its reason.
function _restore_trails!(cache::DNSCache, g)
  for (key, field) in pairs(TRAILS)
    trail = getfield(cache, field)
    (trail === nothing) == !haskey(g, string(key)) ||
      throw(ArgumentError("read_simulation: the stored trails do not fit the stored state's particles ($key)"))
    trail === nothing && continue
    tg = g[string(key)]
    a = _require_tag(tg, string(key), "read_simulation", "ParticleTrail")
    Int(a["capacity"]) == _capacity(trail) ||
      throw(ArgumentError("read_simulation: the stored trail $key keeps $(a["capacity"]) samples, the model's particle " *
                          "scheme $(_capacity(trail))"))
    _empty!(trail)
    for (j, t) in enumerate(a["times"])
      stored = read_points(tg, "sample$j")
      _push!(value -> adapt!(value, stored), trail, t)
    end
  end
  return cache
end


# ————————————————————————————————————————————————————————————————————————————————————————————————
# The run.

function write_simulation(parent::HDF5.H5DataStore, name::AbstractString, sim::Simulation)
  g, a = _tagged_group(parent, name, "Simulation")
  generator = sim.generator
  model = generator.model
  a["time"], a["time_carry"], a["step"] = sim.clock.time, sim.clock.carry, sim.clock.step
  _write_model(g, "model", model)
  _write_conditions(g, "conditions", generator.conditions)
  write_state(g, "state", sim.state)
  generator.s_w_inv === nothing || (a["s_w_inv"] = generator.s_w_inv)
  sim.rng === nothing || (a["rng"] = UInt64[sim.rng.s0, sim.rng.s1, sim.rng.s2, sim.rng.s3, sim.rng.s4])
  if model isa ParcelModel                        # the step controller's memory
    c = sim.step_policy
    a["controller_qold"], a["controller_q11"], a["controller_dt"] = c.qold, c.q11, c.dt
  end
  model isa DNS && _write_trails(g, sim.cache)
  return g
end

function read_simulation(parent::HDF5.H5DataStore, name::AbstractString; array_family = Array)
  who = "read_simulation"
  g = _require_group(parent, name, who)
  a = _require_tag(g, name, who, "Simulation")
  model = _read_model(g, "model", array_family)
  model isa DNS || array_family === Array ||
    throw(ArgumentError("$who: the parcel and the Langevin models run on the CPU: give `array_family = Array`, or none"))
  conditions = _read_conditions(g, "conditions")
  clock = Clock(a["time"], Int(a["step"]), something(_optional(a, "time_carry"), 0.0))   # 0.1.0 wrote no carry
  s_w_inv = _optional(a, "s_w_inv")
  if model isa ParcelModel
    sim = _assemble(model, conditions, read_state(g, "state"), s_w_inv, nothing, clock)
    c = sim.step_policy
    c.qold, c.q11, c.dt = a["controller_qold"], a["controller_q11"], a["controller_dt"]
    return sim
  end
  rng = Xoshiro(a["rng"]...)
  model isa DNS || return _assemble(model, conditions, read_state(g, "state"), s_w_inv, rng, clock)
  state = _restored_dns_state(g, "state", model)
  trails = _require_group(g, "trails", who)
  return _assemble(model, conditions, state, s_w_inv, rng, clock; restore! = cache -> _restore_trails!(cache, trails))
end


# HT's sugar, matching the field library's: `parent[name] = object` for each type written.
for (T, writer) in ((:FixedDomain, :write_domain), (:ParcelState, :write_state), (:LangevinState, :write_state),
                    (:DNSState, :write_state), (:AbstractForcing, :write_forcing), (:DeferredForcing, :write_forcing),
                    (:Simulation, :write_simulation))
  @eval function Base.setindex!(parent::Union{HDF5.File, HDF5.Group}, object::$T, name::AbstractString)
    $writer(parent, name, object)
    return parent
  end
end

end # module GBGCloudPhysicsHDF5Ext
