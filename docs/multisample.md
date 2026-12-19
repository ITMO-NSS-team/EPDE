# Can several trajectories share one equation?

An oscillator can turn clockwise in one recording and counterclockwise in another.
Averaging the angular velocities can hide the rotation.
Test the structure on each record before requiring equal coefficients.

## Start with the existing discovery workflow

Use separate trajectory IDs, physical units and time grids. Keep the inputs of each trajectory with that trajectory.
Use one fixed physical target in each comparison.

```python
import numpy as np
from epde import EpdeSearch, MultisampleIntersection, TrajectoryData

t = np.linspace(0., 3., 121)
records = [
    TrajectoryData({"t": t}, {"u": 2. + sign*t}, trajectory_id=key)
    for key, sign in [("descending", -1), ("ascending", 1)]
]
options = MultisampleIntersection(
    share=lambda variable, term: term[0]["label"] != "1",
    probe_deletions=True,
)
with EpdeSearch(system_rps_mode="plain", engine="nsga2",
                evaluation_form="weak", default_preprocessor_type="FD",
                multisample_mode="joint", record_candidate_history=True,
                max_deriv_order=(1,), data_fun_pow=2,
                equation_terms_max_number=3, equation_factors_max_number=1,
                population_size=4, training_epochs=1, boundary_width=4) as search:
    result = search.discover(records, intersection=options)

for chart in result.intersection["charts"]:
    print(chart["variable"], chart["target"])
    for support in chart["supports"]:
        print([chart["terms"][j] for j in support["columns"]])
        for tier, fit in support["fits"].items():
            print(tier, fit["status"], fit["records"])
```

This small example illustrates the API. Its search budget and signal are illustrative.
The search can generate duplicate candidates with a small library.
The report gives point estimates without a calibrated radius. In that case the status is `unresolved`.

The opt-in analysis captures proposed plain supports before rank screening and coefficient pooling.
It also records the fitted equations in the native history.
The search still generates candidates using its configured baseline. The report cannot recover an unoffered term.
Use native solver-free multiobjective search with candidate history and a standalone unit token.
In this version, run the analysis without a checkpoint. Existing searches without `intersection` keep their original behavior.

## Interpret the report

- `structure` allows each recording to have its own coefficients.
- `partial` shares the columns selected by `share(variable, term)`. A term is the full list of its factors, with parameters.
  Use `groups={trajectory_id: group_id, ...}` to bind selected columns within each group. Without a selector, this option groups all columns.
- `universal` requires the same coefficients across every recording.
- `columns` indexes `chart["terms"]` in coefficient order. `system_ids` links fitted supports to the original history.
  A structure observed only before fitting or by deletion can have an empty ID list.

Each chart has one variable and one target. Each tier has its own inclusion minima and Pareto front.
Both front fields index `chart["supports"]`.
Read `chart["tiers"][tier]["full_front"]` for the nondominated set across **all** witnesses.
The historical `front` compares the inclusion minima only. A larger support can improve a residual and reach `full_front`.
By default both compare support size and every recorded normalized residual at the returned witness.
Set `include_size=False` to compare only the supplied residual coordinates.
These values describe one feasible point. They need not minimize the worst residual.
`result.front` and `result.cumulative_front` retain the original search objectives.
Use `result.save(path)` and `DiscoveryResult.load(path)` to preserve both reports.

A provisional minimum has at least one proper subset without an exclusion certificate.
`probe_deletions=True` explicitly checks every subset, including the empty right side.
This can require exponentially many fits. It is off by default.
Subset witnesses are extended by zeros and checked again against the larger support.
Nesting conflicts can indicate different calibrations or incompatible metrics.

## Test a measured coefficient constraint

A row block represents `X c = y`. Give the residual radius in the chosen row metric.
An exact radius of zero is appropriate only for known exact constraints.

```python
from epde import CoefficientIntersector, RecordEvaluator

# Two exact calibration equations per recording. The offset changes.
r = {"left": RecordEvaluator([[1, 0], [1, 1]], [2, 5], radius=0),
     "right": RecordEvaluator([[1, 0], [1, 1]], [2, 1], radius=0)}
local = CoefficientIntersector.fit(r, shared=())
partial = CoefficientIntersector.fit(r, shared=(0,))
common = CoefficientIntersector.fit(r)
assert local["status"] == partial["status"] == "witness"
assert common["status"] == "excluded"
assert partial["coefficients"] == {"left": [2, 3], "right": [2, -1]}
```

`witness` means that one coefficient assignment passed all the specified constraints.
`excluded` from the fitter requires a contradiction for the whole support.
For fixed row metrics a positive lower bound on a nonnegative sum of squared residual excesses provides this certificate.
The weights in `certificate` are dual multipliers. They never rank models.
`RecordEvaluator.evaluate(c)` checks that vector alone.
Missing calibration and unsuccessful optimization do not exclude a support.
Use `epde.multisample.fit.exact_fraction` to replay `exact_coefficients` without rounding.

## Specify the error model

For native discovery, `radii` maps each trajectory ID to a calibrated L2 bound in its native row metric.
A calibration callback can instead return keyword arguments for `RecordEvaluator` for each support.
Its arguments are `(trajectory_id, variable, target, features, X, y, row_weights)`.
The following choices have different physical meanings.

1. Supply `weights` as nonnegative row precisions. The squared residual is the weighted sum of squares.
2. Supply `whitener` as a left transform of the residual. For fixed correlated covariance use an independently validated whitening transform.
3. Supply `error_map` with axes `(row, column of [X, y], latent error)`.
   All affected predictors, targets and windows use the same error coordinates within this equation and recording.
   The radius now bounds the norm of the latent correction. The evaluator preserves null-space constraints.
   For a given coefficient vector it computes the minimum-norm correction by exact linear elimination.
   Local optimization can propose a witness. Failure to find one leaves the support unresolved.

Derive the radius independently from the sensor, sampling design or an appropriate calibration experiment.
Estimated variance and correlated windows require a calibrated uncertainty model.
The package does not infer a universal noise level from a fitted residual.
An affine error map represents the specified measurement model. A local linearization does not certify the full nonlinear observation map.
For a common correction across several equations, use the system map below.
The per-target and common-correction tests address different claims.
Dense exact calculations can be expensive for many overlapping windows.

## Compare archived candidate sets

`StructuralIntersector.intersect(records)` accepts a mapping from record ID to a mapping of frozensets of term identities.
Each entry has a `status` and each witness supplies its full `objectives` vector.
Keep the same target, units and objective ordering throughout.
An absent support is unresolved. A verified exclusion on any record rules out a shared structure.
The default objectives use size and every objective on every record, retaining ties.
Use `StructuralIntersector.intersect(records, include_size=False)["full_front"]` for a complexity-free comparison across all witnesses.
The explicit `aggregation="worst_record"` option reproduces an older comparison with a different objective definition.
Never use this summary to filter the full-vector front.
A smaller observed set of witnesses does not establish a unique governing law.

## Test one correction across all equations

Each column of `jacobian` names one physical source of error. Reuse its column across equations and overlapping windows.
The solver finds the shortest correction satisfying `J e = -r`. It uses exact arithmetic on the supplied binary64 values.
This tests the affine model only. Rank is algebraic on those inputs. An off-range residual stays unresolved.

```python
from epde import NoiseScale, coupled_test

# Independent paired readings, prewhitened to equal variance.
scale = NoiseScale.from_pairs([2., 4.], [0., 2.])
# Here the physical experiment specifies a family risk of one in twenty.
# The two entries index the original sensor coordinates, including repeats only once.
radius = scale.radius(2, risk=1/20)
aligned = coupled_test([1., 1.], [[1., 0.], [1., 0.]],
                       radius=radius, return_correction=True)
opposed = coupled_test([1., -1.], [[1., 0.], [1., 0.]], radius=radius)
assert aligned["exact_correction"] == ["-1", "0"]
assert opposed["reason"] == "outside_affine_range"
```

For two independent Gaussian readings with equal covariance, the mean and half-difference are independent.
The mean squared half-difference estimates the variance **of the mean**.
Whiten using a fixed noise shape first. Use the independent contrast rank for the degrees of freedom.
Separate trajectories with different initial states are not repeated readings.
One uncalibrated recording cannot separate arbitrary smooth drift from the signal.
Identical readings do not establish zero error. Use independent sensor information or keep the test unresolved.

For a fixed hypothesis independent of the tested data, pass `variance=scale.variance, df=scale.df` instead of `radius`.
The statistic divided by the row rank has an F reference under this Gaussian model.
Add an explicit `risk` for a decision. For a prespecified family, pass all probabilities to `holm_decisions`, including `None` for missing tests.
The fixed-hypothesis probability does not account for searching the observations.
For an adaptive search use one full-dimensional sensor ball shared across candidates.
Account for multiple recordings in the risk allocation or use a joint sensor chart.
Each compatible candidate has its own correction. This does not imply one correction works for several different candidates.

To check complete native fits, pass `MultisampleIntersection(system_measurements=make_map)`.
EPDE calls `make_map(trajectory_id, equations)` once per record and fitted system.
Each equation supplies `variable`, `target`, `features`, `X`, `y`, `weights` and `coefficients`.
The columns of `X` follow `coefficients`, including a separate intercept only when present.
Return `(residual, jacobian, sensor_radius)` or `None` for a missing measurement model.
For example, stack `X @ coefficients - y` and the corresponding derivatives with respect to the same sensor coordinates.
The map must apply any row transform to both objects. Include all equations and windows.
Read `result.intersection["system_tests"]` by system ID and trajectory.
This analysis uses the native fitted coefficients. It does not refit the system, transfer a local correction, or filter the search.
