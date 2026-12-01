# Stage 9 matched-opacity emission benchmark

The benchmark compares ROBERT, PICASO 4.1, and petitRADTRANS 3.4.0 with fixed
injected atmosphere, gravity, and cloud parameters. Each code uses its native
gas mixing and radiative-transfer solvers.

## Shared inputs

Use the same four ExoMol R=1000 correlated-k tables in all three codes.
The line lists are POKAZATEL for H₂O, Li2015 for CO, UCL-4000 for CO₂, and
YT34to10 for CH₄. The forward driver checks the file SHA-256 values and
records a combined SHA-256 for the pressure, temperature, spectral, and
quadrature axes. The PICASO converter uses the source spectral edges and
stores exact zero coefficients as negative infinity in logarithmic form.
[Forward driver](../../scripts/benchmarks/run_shared_ktable_emission.py)

The matched matrix also uses the same two BoRi collision-induced absorption
(CIA) files for H₂–H₂ and H₂–He. The CIA adapter checks both file hashes.
All three codes disable gas Rayleigh scattering for this comparison.
[CIA adapter](../../examples/benchmarks/shared_cia.py)

The first archived R=100 bin starts at 0.300000 µm. The shared molecular tables
start at 0.300209 µm. Every matched run uses the 368 complete archived bins
with edges from 0.303014 to 12.000000 µm, including all 300 bins in the
0.6–12 µm paper comparison.

## Retrieval sets

| Set | Injected data and retrieval setup |
| --- | --- |
| Paired CO control | PICASO injects the clear inverted spectrum and ROBERT retrieves it with 30 ppm uncertainty. One arm uses each code's native line tables. The second arm uses the shared line tables. Both arms disable CIA. |
| Matched matrix | Six ordered injector and retriever pairs, four atmospheric scenarios, and three noise levels give 72 runs. This includes 48 runs involving PICASO and 24 between ROBERT and petitRADTRANS. All runs use the shared line and CIA inputs. |

The older 24-run ROBERT and petitRADTRANS shared-table suite used HITEMP for
CO. Use a separate result directory for the Li2015 suite.

## Execution and checks

1. Pin the ROBERT Git commit and record the PICASO and petitRADTRANS versions.
2. Run [the forward launcher](../../scripts/benchmarks/launch_stage9_forward.sh)
   for each code and each opacity set. Save the forward products outside the archive.
3. Check that each forward product has finite spectra and CO responses for every
   scenario. Verify the comparison bins and opacity hashes.
4. Submit [the matched retrievals](../../scripts/benchmarks/queue_matched_stage9.sh)
   with Glamdring's `addqueue` wrapper. The launcher validates the forward
   products before starting MultiNest. Each fit uses 400 live points and runs
   to convergence without an iteration cap.
5. After the two control fits converge, run
   [the figure script](../../scripts/benchmarks/plot_paired_stage9.sh).
   Save the 1-sigma and 2-sigma intervals, posterior median model, and 100
   weighted posterior draws.

The jobs can start only when the matching forward files pass validation.
Check the saved products as well as the Slurm status before reporting a result.

## Line-only forward result

The line-only forward check passed for all four scenarios in all three codes.
The table gives the root mean square difference in eclipse depth over the
300 bins from 0.6 to 12 µm for the clear, inverted atmosphere.

| Code pair | Native line tables (ppm) | Shared line tables (ppm) |
| --- | ---: | ---: |
| ROBERT and PICASO | 48.14 | 7.55 |
| ROBERT and petitRADTRANS | 2.92 | 2.59 |
| PICASO and petitRADTRANS | 49.22 | 7.30 |

These spectra use ROBERT commit `8ec4d6d5803bda5d5966901ad8207ae7e04b4fb4`.
Both sets disable CIA and gas Rayleigh scattering and use the same complete
comparison bins.

## Shared-CIA forward result

All three codes produced finite spectra and CO responses for all four cases
with the same four molecular files and two CIA files. The carbon monoxide
response uses a central difference with a 0.1 dex perturbation on each side.
The table gives eclipse-depth RMS differences over 0.6–12 µm in ppm.

| Atmosphere | ROBERT and PICASO | ROBERT and petitRADTRANS | PICASO and petitRADTRANS |
| --- | ---: | ---: | ---: |
| Clear, non-inverted | 4.35 | 1.78 | 3.19 |
| Clear, inverted | 7.61 | 2.58 | 7.33 |
| Grey absorbing cloud, non-inverted | 1.99 | 0.87 | 1.37 |
| Grey scattering cloud, non-inverted | 0.80 | 9.91 | 9.82 |

## Earlier PICASO forward controls

Stage 2 tests each molecular absorber separately. The native PICASO SH4
solver divides the source-function gradient by layer optical depth. The new
CH₄ table contains exact zero coefficients. The control reports a case as
unsupported when the solver receives zero layer optical depth and continues
with the other cases. It preserves the original opacity coefficients.

Stage 3 reports the two H₂–He-only cases as unsupported in PICASO. The
frozen PICASO exclusion API cannot select H₂–He independently of H₂–H₂.
