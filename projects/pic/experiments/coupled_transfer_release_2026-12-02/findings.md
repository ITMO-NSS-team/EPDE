# Can reusing a fitted equation in another slot improve EPDE discovery?

Cross-slot reorientation helped retain a governing system on one clean cylinder-wake run. It also cost a terminal recovery on a Lotka–Volterra run and a Lorenz run. Across all 19 same-release pairs it produced zero gains or losses in registered recovery in scored history or on the cumulative front. These observations support keeping `cross_slot_reorientation` opt-in. [Protocol, eligibility and paired scope](protocol.md)

## Paired recovery on the same release

Both arms use the full supplied trajectory, the same measurements and optimizer seed, and the same epoch budget. The active front contains the nondominated terminal population. The cumulative front contains the nondominated systems handed over throughout the search. Every system is compared using weak WAPE and dyadic coefficient instability for every equation slot simultaneously. Distinct systems tied on the entire vector are retained. Recovery records whether the corresponding front contains a registered governing system. The numbers of front members do not establish superiority.

| Terminal active front | Pairs | On only | Off only | Both recover | Neither recovers |
|---|---:|---:|---:|---:|---:|
| Lotka–Volterra | 6 | 0 | 1 | 2 | 3 |
| Lorenz | 6 | 0 | 1 | 3 | 2 |
| Cylinder wake | 6 | 1 | 0 | 1 | 4 |
| Clean inviscid Burgers control | 1 | 0 | 0 | 1 | 0 |
| **All direct pairs** | **19** | **1** | **2** | **7** | **9** |

For scored history and the cumulative front, each endpoint had 16 shared recoveries and three shared misses. The disabled arm reproduced every historical active and cumulative front member and its full objective vector in all 19 cases. The three seeds per noise condition vary the search on the same physical recording.

## Full 15-dataset comparison with historical native search

All 96 release-on searches and all 19 additional release-off controls finished. All 96 release-on first epochs matched their historical references. The complete terminal active front matched in 82 of 96 cases, and the complete cumulative front also matched in 82 of 96 cases. All 78 single-slot controls, including the six hidden-column cases, reproduced every fitted member and numerical vector on both fronts and had zero transfer offers. The six hidden-column cases retain the forcing in the underlying KdV dynamics; both searches missed the registered full law in those cases.

| Full record | Cases | Registered history, native / on | Terminal active, native / on | Cumulative, native / on |
|---|---:|---:|---:|---:|
| Main, clean | 45 | 41 / 41 | 37 / 37 | 35 / 35 |
| Main, 5% noise | 45 | 36 / 36 | 21 / 20 | 26 / 26 |
| KdV, forcing column hidden, clean | 3 | 0 / 0 | 0 / 0 | 0 / 0 |
| KdV, forcing column hidden, 5% noise | 3 | 0 / 0 | 0 / 0 | 0 / 0 |

The unchanged clean active total conceals an exchange. Of 45 paired cases, 36 recovered in both, seven missed in both, one gained and one lost. With 5% noise, 20 recovered in both, 24 missed in both and one lost. Registered history and cumulative recovery had no gains or losses in either noise stratum. The historical comparison also includes release-level implementation changes. The direct same-release pairs isolate the switch. [All numerical fronts, evidence by case and paired outcomes](../coupled_transfer_pool_validation_2026-12-02/verified-panel.zip)

## Joint Pareto comparison across arms

Within each matched case, the union front contains every nondominated system from the two arms, including distinct systems with identical vectors. An arm covers the other if every vector from the other arm has an equal or componentwise-better vector in this arm. Among the 19 direct comparisons, five had equal front vectors and 14 had trade-offs: each arm contributed points the other could not cover. This held separately for the active and cumulative fronts. The 14 comprised all six wake pairs, five Lorenz pairs and three Lotka–Volterra pairs. In the historical comparison, 82 pairs were equal and the same 14 had trade-offs for each front type. Neither comparison had a case in which one arm covered the entire other arm without reciprocal coverage. This matters even in the clean wake case with a registered active gain. [All 230 union fronts, tied members, strict-dominance witnesses and paired fitting work](../coupled_transfer_pool_validation_2026-12-02/union-pareto-evidence.zip) · [Independent union verifier](../coupled_transfer_pool_validation_2026-12-02/compare_union_fronts.py)

## Where transfer helped or failed

| Coupled dataset | Offers | Exact whole-system handovers | Recorded admissions | Survived the first selection after admission |
|---|---:|---:|---:|---:|
| Lotka–Volterra | 28 | 53 | 29 | 5 |
| Lorenz | 112 | 94 | 64 | 0 |
| Cylinder wake | 376 | 637 | 240 | 90 |

An offer can yield multiple fitted variants. Each of the 12 first registered Lotka–Volterra and Lorenz systems arose through native assembly before any transfer offer. In the noisy Lorenz seed 30129801 the textbook system appeared only in the enabled run's history. Native assembly produced it after the first offer, and it reached neither terminal front. The registry also accepts equivalent systems. Both arms recovered one on the cumulative front in that case.

The clearest positive example is clean wake seed 30129802. Both arms first discovered the governing system natively at scoring call 9,175. After epoch 149 a donor from the pressure slot already contained a legal target for the velocity slot. The ordinary fitter scored the reoriented equation at call 179,536. Handover event 107,265 preserved its orientation and the two other equations. The trace connects it to admission and survival of system 101019 at the last population selection. That identity also appears on the cumulative front. Three registered systems reached the final active front with transfer enabled and zero did with transfer disabled. The trace supports direct attribution for one of the three.

System 101019 was absent from the epoch-149 population and present at epoch 150. Its first exact whole-system handover on the complete trace was the transfer-linked event. The receipt includes the fitted equations, both full objective vectors, the raw-record hashes and the matching records in the portable archive. [Verified admission, first handover and epoch boundaries](../coupled_transfer_pool_validation_2026-12-02/wake-retention-proof.json)

Clean wake seed 30129801 shows the limit of this mechanism. Of 49 offers, 31 targeted the second velocity component. None contained all terms of either registered second-momentum equation. Both arms missed the governing system. Ten fitted identities from offered handovers also occur on the cumulative front. An identity match alone cannot establish which occurrence first put the system there. The archived scan records do not identify the full support of every rejected donor.

The 150-epoch budgets match across each coupled pair. The search trajectories can still differ in actual coefficient solves, dyad and survival solves, logical scoring calls and process CPU time. Coefficient and dyad work increased in both Lotka–Volterra noise strata. Aggregated Lorenz work fell on clean data and rose at 5% noise. On clean wake seed 30129801 there were 3,243 fewer logical calls with transfer on and 1,722 more coefficient solves. A single work counter would obscure this difference. [Counting implementation](../exact_fit_reuse_2026-12-02/counters.py)

## Scope and follow-up

Twelve of the 15 datasets have a single equation slot. Those datasets test propagation of the release through existing workflows. Direct scientific evidence for the operator covers the three coupled recordings. The independent Lorenz scorer reproduced 93 equation verdicts and 22 system verdicts on the historical fixture. The 304 targeted package tests include independent founder pools, custom token families and multi-trajectory bookkeeping. [Scorer parity](../coupled_transfer_pool_validation_2026-12-02/lorenz_identity/parity_receipt.json) · [Package tests](../coupled_transfer_pool_validation_2026-12-02/package-tests.json)

The fitted donor must contain a legal target and remain compatible with the receiving equations. Current telemetry combines two reasons for excluding a proposed support. A donor term can already be another equation's target, or the proposed target can already occur in another equation. The current operator preserves the other slots. To distinguish a conflict from a missing donor, record both reasons and the full donor support on new coupled recordings. Replay the same candidate snapshots and equal native fitting work with and without a refit of the conflicting slots. Report which equations change, whether the governing support fits, and its fate on the full joint Pareto front. A transferable default would also require paired live searches on those new recordings. [Opportunity trace and validation](../coupled_transfer_pool_validation_2026-12-02/audit_scan_trace.py)

Both search workers ran single-threaded on separate cores with CPU and memory headroom checks. One duplicate archive readback shared a worker core for 5.87 seconds during a Lotka–Volterra search. It added a third process during that interval. The two-core ceiling held. Treat wall-time measurements from the affected run as descriptive.

After the searches ended, the publication-checkout readers independently verified all 115 receipts, 19 direct pairs and 230 cross-arm fronts. The source verifier rejected an initially mistyped expected commit. Reading the exact full hash from the frozen checkout and rerunning the verifier passed. All eleven preregistered Lorenz scorer inputs also passed their final hash checks. [Verification commands and evidence formats](../coupled_transfer_pool_validation_2026-12-02/README.md)

<details>
<summary>Complete registered recovery outcomes by dataset, measurement noise and comparison</summary>

<!-- verified release panel start -->
## Final verified paired outcomes on the pool-compatible release

Production commit `f2382e4e9cde2fa807bc0a0789285b9a6c7f7246`. Package SHA-256 `015f8d990969683fee3c0afd24a75586aa6ef7a9d24573dec5acbb86897b0f0b`.

115/115 release searches and 19/19 same-release pairs passed receipt verification. Each cell lists gains, losses, shared hits and shared misses in that order. A gain means recovery only with the release switch on. Each comparison uses its named baseline. The denominator excludes cases awaiting a verified pair.

### Historical native against release on

| Dataset | Noise | Paired / planned | History | Active | Cumulative |
|---|---:|---:|---|---|---|
| kdv_cossin (hidden column) | 0% | 3 / 3 | 0 / 0 / 0 / 3 | 0 / 0 / 0 / 3 | 0 / 0 / 0 / 3 |
| kdv_cossin (hidden column) | 5% | 3 / 3 | 0 / 0 / 0 / 3 | 0 / 0 / 0 / 3 | 0 / 0 / 0 / 3 |
| ac | 0% | 3 / 3 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 |
| ac | 5% | 3 / 3 | 0 / 0 / 3 / 0 | 0 / 0 / 0 / 3 | 0 / 0 / 0 / 3 |
| burgers | 0% | 3 / 3 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 |
| burgers | 5% | 3 / 3 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 |
| burgers_inviscid | 0% | 3 / 3 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 |
| burgers_inviscid | 5% | 3 / 3 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 |
| duffing | 0% | 3 / 3 | 0 / 0 / 0 / 3 | 0 / 0 / 0 / 3 | 0 / 0 / 0 / 3 |
| duffing | 5% | 3 / 3 | 0 / 0 / 0 / 3 | 0 / 0 / 0 / 3 | 0 / 0 / 0 / 3 |
| kdv | 0% | 3 / 3 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 |
| kdv | 5% | 3 / 3 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 |
| kdv_cossin | 0% | 3 / 3 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 |
| kdv_cossin | 5% | 3 / 3 | 0 / 0 / 0 / 3 | 0 / 0 / 0 / 3 | 0 / 0 / 0 / 3 |
| ks | 0% | 3 / 3 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 |
| ks | 5% | 3 / 3 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 |
| lorenz | 0% | 3 / 3 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 |
| lorenz | 5% | 3 / 3 | 0 / 0 / 3 / 0 | 0 / 1 / 0 / 2 | 0 / 0 / 3 / 0 |
| lv | 0% | 3 / 3 | 0 / 0 / 3 / 0 | 0 / 1 / 2 / 0 | 0 / 0 / 3 / 0 |
| lv | 5% | 3 / 3 | 0 / 0 / 3 / 0 | 0 / 0 / 0 / 3 | 0 / 0 / 3 / 0 |
| ns | 0% | 3 / 3 | 0 / 0 / 2 / 1 | 1 / 0 / 1 / 1 | 0 / 0 / 2 / 1 |
| ns | 5% | 3 / 3 | 0 / 0 / 1 / 2 | 0 / 0 / 0 / 3 | 0 / 0 / 1 / 2 |
| ode | 0% | 3 / 3 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 | 0 / 0 / 0 / 3 |
| ode | 5% | 3 / 3 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 | 0 / 0 / 1 / 2 |
| pde_compound | 0% | 3 / 3 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 |
| pde_compound | 5% | 3 / 3 | 0 / 0 / 2 / 1 | 0 / 0 / 2 / 1 | 0 / 0 / 2 / 1 |
| pde_divide | 0% | 3 / 3 | 0 / 0 / 3 / 0 | 0 / 0 / 0 / 3 | 0 / 0 / 0 / 3 |
| pde_divide | 5% | 3 / 3 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 |
| vdp | 0% | 3 / 3 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 |
| vdp | 5% | 3 / 3 | 0 / 0 / 3 / 0 | 0 / 0 / 0 / 3 | 0 / 0 / 0 / 3 |
| wave | 0% | 3 / 3 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 |
| wave | 5% | 3 / 3 | 0 / 0 / 3 / 0 | 0 / 0 / 0 / 3 | 0 / 0 / 1 / 2 |

### Same release with the switch off and on

| Dataset | Noise | Paired / planned | History | Active | Cumulative |
|---|---:|---:|---|---|---|
| burgers_inviscid | 0% | 1 / 1 | 0 / 0 / 1 / 0 | 0 / 0 / 1 / 0 | 0 / 0 / 1 / 0 |
| lorenz | 0% | 3 / 3 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 |
| lorenz | 5% | 3 / 3 | 0 / 0 / 3 / 0 | 0 / 1 / 0 / 2 | 0 / 0 / 3 / 0 |
| lv | 0% | 3 / 3 | 0 / 0 / 3 / 0 | 0 / 1 / 2 / 0 | 0 / 0 / 3 / 0 |
| lv | 5% | 3 / 3 | 0 / 0 / 3 / 0 | 0 / 0 / 0 / 3 | 0 / 0 / 3 / 0 |
| ns | 0% | 3 / 3 | 0 / 0 / 2 / 1 | 1 / 0 / 1 / 1 | 0 / 0 / 2 / 1 |
| ns | 5% | 3 / 3 | 0 / 0 / 1 / 2 | 0 / 0 / 0 / 3 | 0 / 0 / 1 / 2 |

### Offers before recovery in the coupled searches

The fit cutoff is the first registered equation in any slot. The final column counts first registered whole-system handovers whose recorded transfer preserved the offered orientation and every unrelated recipient equation.

| Dataset | Noise | Offer before fit / cases with a fit | Offer by cap / cases without a fit | Direct first system handovers |
|---|---:|---:|---:|---:|
| lorenz | 0% | 0 / 3 | 0 / 0 | 0 |
| lorenz | 5% | 0 / 3 | 0 / 0 | 0 |
| lv | 0% | 0 / 3 | 0 / 0 | 0 |
| lv | 5% | 0 / 3 | 0 / 0 | 0 |
| ns | 0% | 0 / 3 | 0 / 0 | 0 |
| ns | 5% | 0 / 3 | 0 / 0 | 0 |

The historical comparison measures the release package as a whole. The same-release comparison isolates the switch on these records and seeds. The event counts distinguish an offer that preceded a registered fit or handover from a first handover directly linked to the transferred support. Each archive records first occurrences and epoch populations. Repeated fit and handover identities outside individual attempts are unavailable.

The portable ZIP includes the native fixture, all verified candidate front IDs, equations and complete numerical vectors, direct comparisons, pre-law opportunity counts, failure records and paired counts by dataset and noise. Run `python export_panel.py --verify <bundle.zip>` to check the portable evidence. [Download the verified panel evidence](../coupled_transfer_pool_validation_2026-12-02/verified-panel.zip)

<!-- verified release panel end -->

</details>
