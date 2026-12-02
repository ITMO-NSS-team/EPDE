# Token-pool compatibility comparison

This runner uses the original 96 native case settings and measurements. The 90 main cases span 15 datasets, three seeds and clean or 5% channel-relative noise. Six additional forced-KdV cases hide the supplied forcing column. The entire trajectory enters discovery and fitting, with 50 epochs for scalar cases and 150 epochs for Lotka–Volterra, Lorenz and Navier–Stokes. The production comparison uses compatibility-corrected release `f2382e4`. The earlier 22d7969 diagnostic retains its own seal and can support a pre-offer prefix comparison on shared cases. [Sealed native fixture](../coupled_transfer_release_2026-12-02/native_baseline.json.gz)

All 304 targeted package tests passed on the exact corrected release. The separate 22d7969 diagnostic contains three on and three off receipts, their numerical fronts and the scan counters from that earlier package. [Corrected package test receipt](package-tests.json) · [22d7969 diagnostic evidence](../coupled_transfer_release_2026-12-02/diagnostic-22d7969-panel.zip)

The worker observes exact duplicates, active support compatibility in the receiving pool, legal targets and conflicts, and proposal creation before the ordinary fitter runs. The trace records logical scored calls and eligible whole-system handover counts at each scan decision. Each offered raw support has a scan ID and identifies whether the native donor and receiver use distinct token-pool wrappers. The native fit origin reuses that same ID. Scans identify the timing of recorded decisions. A recorded legal target is insufficient to identify an unoffered exact governing support. [Scan recorder](scan_trace.py) · [Independent scan audit](audit_scan_trace.py)

The primary experiment report remains in the original research study. The compact verifier exports complete joint active and cumulative numerical fronts with tied member identities. The standalone direct-arm comparison takes an explicit output root and verifies both arms against the same sealed source and observations. [Direct comparison](compare_release_arms.py) · [Portable evidence export](export_panel.py)

## Reproducing the panel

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
