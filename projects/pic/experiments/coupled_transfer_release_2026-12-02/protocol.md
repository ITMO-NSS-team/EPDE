# Equal-epoch comparison of cross-slot reorientation

Test whether reusing the active terms of a fitted parent equation in a different equation slot improves recovery across the benchmark. The receiving slot must already admit one of those terms as its target. The switch reuses the first mutation opportunity for an exact duplicate and sends the result to the ordinary fitter and population selection. All case identities and reference equations stay outside the operator.

## Comparisons and measurements

The historical comparison pairs 96 new searches with the native benchmark on identical observations, optimizer seeds, full trajectories, weak window plans and epoch budgets. It measures the entire release. The switch comparison pairs 19 of those searches with new runs on the same release, changing only `cross_slot_reorientation`. The budgets are 150 epochs for the coupled cases and 50 for scalar cases. Both arms use the historical fixed-grid trigonometric grammar and refinement at 2,400 logical calls. The search records elapsed time, logical scoring calls and actual fitting work separately. [Frozen native settings, observation hashes and fronts](native_baseline.json.gz) · [Runner and reproduction commands](../coupled_transfer_pool_validation_2026-12-02/README.md)

| Group | Search-on cases | Same-release off controls |
|---|---:|---:|
| Three coupled datasets, three seeds, clean and 5% noise | 18 | All 18 |
| Twelve scalar datasets, three seeds, clean and 5% noise | 72 | One clean inviscid Burgers case |
| Forced KdV with supplied forcing column hidden, three seeds, clean and 5% noise | 6 | 0 |

The noise is channel-relative Gaussian measurement noise. Repeated draws and optimizer seeds reuse each dataset's physical recording. The six hidden-column cases retain their physical forcing. Van der Pol supplies an unforced specificity check under its own benchmark criteria. Discovery, coefficient fitting and numerical front construction use the entire supplied trajectory.

## Recovery, trade-offs and attribution

Evaluate registered recovery in scored history, on the terminal active front and on the cumulative handover front. Retain separate calibrated, literal and shape-only results when the registry defines them. Use its existing wake continuity and pressure–Poisson criteria. Report paired gains, losses, shared recoveries and shared misses by dataset and noise. Within each numerical front minimize the complete joint vector of weak WAPE and dyadic coefficient instability for every equation slot. Retain all tied systems and their fitted equations. [Scoring and full-vector checks](../coupled_transfer_pool_validation_2026-12-02/verify_release.py)

Trace exact duplicates, compatible donor supports, legal recipient targets, conflicts, actual offers, fitted variants, handovers, admissions and generation survival. Link a direct contribution to a particular offer by its scan ID, target, retained support and other equation slots. Check the matched search prefix before interpreting a later difference. An offered structure can change during fitting. An earlier native discovery, aggregate availability, and a later change in population membership each answer a different question. [Clocked opportunity audit](../coupled_transfer_pool_validation_2026-12-02/audit_scan_trace.py) · [Direct-arm reader](../coupled_transfer_pool_validation_2026-12-02/compare_release_arms.py)

## Revisions and resources

The initial package at `22d7969` compared whole token-pool objects for identity. Three complete paired diagnostic cases exposed a false rejection between native founders that used distinct wrappers around the same token families. The corrected package at `f2382e4` checks the actual bindings and evaluators and rebinds copied terms to the receiving pool. Its 188 scientific source and loader files have SHA-256 `015f8d990969683fee3c0afd24a75586aa6ef7a9d24573dec5acbb86897b0f0b`. The corrected comparison has its own complete enrollment and never counts a diagnostic run toward a new pair. Earlier incomplete startup and trace-export attempts contribute zero scored pairs. [Six diagnostic receipts](diagnostic-22d7969-panel.zip) · [Package tests](../coupled_transfer_pool_validation_2026-12-02/package-tests.json)

The approved host envelope allows two single-thread search workers on distinct logical CPUs with CPU and RAM headroom checks. Each worker has a 12% Windows hard cap on the eight-logical-CPU test host. Historical wall times were measured under different scheduling conditions. Logical scored calls and measured solve counts distinguish search work from scheduling delay.
