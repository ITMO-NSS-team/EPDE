# Frequency-fit cost and fixed-grid accuracy

Reusing the layout of weak quadrature windows reduced main-thread CPU cycles in all 36 paired repetitions of a complete frequency fit. The median paired reduction was **16.4%**. Each pair returned exactly the same frequencies and used the same number of coefficient solves. The candidate equation was supplied in each case. Search speed and held-out equation recovery remain unmeasured. [Paired measurements](fits.csv) · [Protocol](protocol.md)

## Continuous fitting

Each row covers six pairs, with alternating timing order. The window samples, weights, starting frequencies, optimizer and alias checks were identical. EPDE formed each strided window layout once per distinct contiguous array layout in a term and applied it to the current probe's values. Noncontiguous arrays used the existing sliding-window operation. [Implementation](../../../../epde/operators/common/frequency_fit.py) · [Comparison driver](compare.py)

| Supplied equation | Noise | Fitted angular frequencies, both versions | Solves per fit | Median paired CPU cycles saved |
|---|---:|---|---:|---:|
| Duffing | 0% | 1.00000 | 156 | 13.4% |
| Duffing | 5% | 1.00130 | 168 | 12.6% |
| Forced oscillator | 0% | 1.99555 | 126 | 14.1% |
| Forced oscillator | 5% | 1.99317 | 122 | 15.2% |
| Forced KdV | 0% | 0.99951 time, 0.99928 space | 254 | 25.9% |
| Forced KdV | 5% | 1.50994 time, 3.02743 space | 349 | 25.0% |

Both KdV frequencies are 1 in the generating equation. The noisy KdV miss reproduces under both implementations. Wall time varied under the 2% host cap. Median wall time fell in five conditions and rose from 30 to 265 ms for the noisy forced oscillator despite fewer measured thread cycles in all six of its pairs. The CSV retains every timing. [Paired measurements](fits.csv)

An earlier replay repeated that KdV window on twelve additional 5% noise draws. The temporal frequency ranged from 1.479 to 1.514 and the spatial wavenumber from 2.987 to 3.100. The median fitted coefficient of the dispersion term was −0.0069 against a generating value of −1. Replacing just the noisy dispersion column with its clean counterpart returned median frequencies of 0.999 and 0.995 after resolving equivalent frequencies on the sampled rows. This points to the forcing term compensating for dispersion error on this measurement design. [Dispersion replay and controls](../kdv_cossin_dispersion_2026-11-24/results.json)

## Fixed proposals

Removing a linear trend separately along each axis before the native two-peak Hann estimator gave **zero gains and zero losses** at the existing 1% frequency criterion. Across four system/axis combinations, one clean record and twelve noisy draws each, both methods hit in 13 paired observations and missed in 39. Candidate identification used only the training field. The generating frequency was consulted after both lists had been constructed. [All candidate lists and errors](proposals.csv)

| Full record and axis | Generating frequency | Clean hits, native / detrended | Noisy hits out of 12, native / detrended | Median nearest error at 5% noise, native / detrended |
|---|---:|---|---|---|
| Duffing, time | 1 | 0 / 0 | 0 / 0 | 12.21% / 12.22% |
| Forced oscillator, time | 2 | 1 / 1 | 12 / 12 | 0.102% / 0.098% |
| Forced KdV, time | 1 | 0 / 0 | 0 / 0 | 12,620% / 11,384% |
| Forced KdV, space | 1 | 0 / 0 | 0 / 0 | 6,730% / 6,730% |

The clean KdV field yielded empty native lists on both axes. Detrending yielded a distant temporal peak and an empty spatial list. On noisy KdV the listed peaks were far above the generating frequencies. On the full forced-oscillator record the native list already contained the drive. An earlier study of a shorter training prefix found a benefit from a repeat-period proposal on that oscillator and no gain on short Duffing. Record duration and initial state both matter. The fixed-grid default retains its existing estimator. [Candidate lists](proposals.csv) · [Repeat-period and transfer study](../signal_only_frequency_2026-11-23/findings.md)

## Release replay on 2026-12-02

The release replay rebuilt the same six inputs from their archived window plans. All 36 measured pairs reproduced their frequencies and solve counts exactly. All 104 fixed-proposal rows reproduced the same grids, errors and hit decisions. Reusing the layouts took fewer main-thread cycles in every pair. The median saving was 15.8%, compared with 16.4% in the original run. Median savings across the six system and noise conditions ranged from 12.0% to 26.6% in the replay. These are repeated timings on the original three recordings with the equation structure supplied. Noisy forced KdV retained its original frequency error. [Replay timings](replay-2026-12-02/fits.csv) · [Exact comparisons and file digests](replay-2026-12-02/verification.json)

The published driver reads the reference fitter from Git at `511e1c5` and checks the field hashes before each noise condition. The protocol gives the command for writing a fresh output directory. [Reproduction protocol](protocol.md)
