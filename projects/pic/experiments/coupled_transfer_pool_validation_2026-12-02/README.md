# Token-pool compatibility comparison

The release exposes the operator as `EpdeSearch(..., cross_slot_reorientation=True)` or `evolution.cross_slot_reorientation` in a search configuration. It uses the first mutation opportunity of an exact duplicate child in solver-free, plain weak NSGA-II with per-variable niching. The donor equation's fitted terms must use token families available to the recipient and already include a legal target for its slot. Native coefficient fitting and population selection then evaluate the proposed system. The measured revision defaults to `False`. The experiment sets the switch explicitly in both arms.

This runner uses the original 96 native case settings and measurements. The 90 main cases span 15 datasets, three seeds and clean or 5% channel-relative noise. Six additional forced-KdV cases hide the supplied forcing column. The entire trajectory enters discovery and fitting, with 50 epochs for scalar cases and 150 epochs for Lotka–Volterra, Lorenz and Navier–Stokes. The production comparison uses compatibility-corrected release `f2382e4`. The earlier 22d7969 diagnostic retains its own seal and can support a pre-offer prefix comparison on shared cases. [Sealed native fixture](../coupled_transfer_release_2026-12-02/native_baseline.json.gz)

All 304 targeted package tests passed on the exact corrected release. The separate 22d7969 diagnostic contains three on and three off receipts, their numerical fronts and the scan counters from that earlier package. [Corrected package test receipt](package-tests.json) · [22d7969 diagnostic evidence](../coupled_transfer_release_2026-12-02/diagnostic-22d7969-panel.zip)

The worker observes exact duplicates, active support compatibility in the receiving pool, legal targets and conflicts, and proposal creation before the ordinary fitter runs. The trace records logical scored calls and eligible whole-system handover counts at each scan decision. Each offered raw support has a scan ID and identifies whether the native donor and receiver use distinct token-pool wrappers. The native fit origin reuses that same ID. Scans identify the timing of recorded decisions. A recorded legal target is insufficient to identify an unoffered exact governing support. [Scan recorder](scan_trace.py) · [Independent scan audit](audit_scan_trace.py)

The primary report describes paired recovery, fitted work and each transferable mechanism the traces can establish. The compact verifier exports the complete numerical active and cumulative fronts with ties. The direct-arm comparison checks both arms against the same sealed source and observations. [Primary report](../coupled_transfer_release_2026-12-02/findings.md) · [Direct comparison](compare_release_arms.py) · [Portable evidence export](export_panel.py)

## Reproducing the panel

The portable verifier reads the evidence format from the ZIP manifest. The earlier diagnostic uses format 1. Format 2 adds the clocked scan records and a per-case `scan-windows.csv` table. Both formats retain the complete numerical fronts and paired results. From this directory, check the diagnostic now, or the corrected ZIP after the campaign finishes.

```powershell
python export_panel.py --verify ../coupled_transfer_release_2026-12-02/diagnostic-22d7969-panel.zip
python export_panel.py --verify verified-panel.zip
python compare_union_fronts.py --verify
```

The last command checks the Pareto fronts obtained by pooling the two arms within each matched case and front type. It reads both ZIPs in this directory, verifies a surviving opposite-arm dominance witness for each excluded member and checks every retained vector against the opposite arm. An arm-qualified system ID indexes the fitted equations in the main evidence bundle. [Union front reader](compare_union_fronts.py)

Use the Windows benchmark environment and set `$checkout` to a clean checkout of the corrected package. From this directory, seal the two roots and register the 19 same-package off controls. These include one inviscid Burgers control and all 18 coupled cases. Start the two-lane runner with the explicit output root. The initial schedule fills both lanes with coupled cases and runs the scalar check as soon as a lane becomes free.

```powershell
$offRoot = 'runs-final/direct-controls'
python campaign.py seal $checkout --root runs-final
python campaign.py seal $checkout --root $offRoot
$keys = @('burgers_inviscid:30129801:0', 'lv:30129801:0')
$keys += foreach ($dataset in @('lv', 'lorenz', 'ns')) {
    foreach ($seed in 30129801..30129803) {
        foreach ($noise in @(0, 5)) {
            $key = '{0}:{1}:{2}' -f $dataset, $seed, $noise
            if ($key -ne 'lv:30129801:0') { $key }
        }
    }
}
$keys | Set-Content -Encoding utf8 (Join-Path $offRoot 'registered-roster.txt')
python schedule_release.py run --checkout $checkout --root runs-final --priority `
    on:lv:30129801:0 on:ns:30129801:0 off:burgers_inviscid:30129801:0 `
    on:burgers_inviscid:30129801:0 off:lv:30129801:0 off:ns:30129801:0
```

The two workers apply native Windows per-process caps and one numerical thread each. The scheduler shares a worker core and checks host CPU and available memory before starting a numerical stage. Both program and package digests appear in the output seals. For a one-epoch instrument check on clean Lotka–Volterra and inviscid Burgers, run `python smoke_release.py $checkout smoke` using an output directory that does not already exist.

## Lorenz post-run scoring

The portable scorer uses the historical symbolic identity rules with the full clean Lorenz arrays and a checkout-relative loader. The symbolic code runs after search and only for the Lorenz registry. The portable and historical scorers produced identical outputs on 93 representative equation keys, including 34 governing identities or laws, and 22 complete systems. The parity check also compared the actual clean coordinate and field file hashes and the replay-stage counters. Run `python lorenz_identity/check_parity.py $checkout --core 7` when that numerical slot is free. [Parity inputs](lorenz_identity/parity_fixture.json) · [Historical source hashes and expected verdicts](lorenz_identity/parity_receipt.json)
