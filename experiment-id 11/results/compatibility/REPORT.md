# Compatibility study measurements

Tables show arithmetic means over training seeds 42, 43 and 44. Error and movement are smaller-is-better. Identification and recovery rates are fractions. Each CSV row identifies its source JSON, which includes per-slot measurements, trajectories, distributions and condition-specific denominators. [Per-seed CSV](per_seed.csv)

## Training-only selection

| Address beta | Unrestricted score | Gated, scale 0.25 | Gated, scale 1 | Gated, scale 4 |
|---:|---:|---:|---:|---:|
| 2 | 2.1271 | 0.8369 | 0.8633 | 1.7521 |
| 8 | 1.5188 | 0.8368 | 0.8654 | 1.2253 |
| 32 | 1.0980 | 0.8339 | 0.8445 | 0.9811 |

Selected beta 32 on unrestricted soft writes, then initial dispersion multiplier 0.25 on gated writes at that beta. [Validation components by seed](validation.json)

## Synthetic stability

### Synthetic · 8 slots · frozen

| Write arm | Old cue ID | Old clean MSE | Rare old MSE | Min spacing / initial | Distant mass / row | Mean spacing / initial | Incoming MSE reduction | Swaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hard | 0.9583 | 0.2924 | 0.0008371 | 2.036 | 0.1429 | 1.055 | 0.02879 | 0 |
| Legacy soft | 0.4167 | 4.234 | 10.11 | 0.006563 | 0.0935 | 1.436 | 0.95 | 0 |
| Augmented soft | 0.7917 | 0.9763 | 4.53 | 0.002314 | 0.1429 | 0.9956 | 0.08871 | 0 |
| Gated | 0.9583 | 0.2643 | 0.0007658 | 1.601 | 1.782e-12 | 1.044 | 0.00644 | 0 |
| Gated + cutoff | 0.9583 | 0.2656 | 0.0007658 | 1.7 | 0 | 1.045 | 0.005979 | 0 |
| Gated + retention | 0.9583 | 0.2643 | 0.0007658 | 1.601 | 1.782e-12 | 1.044 | 0.00644 | 0 |
| Soft + retention | 0.7917 | 0.8422 | 3.401 | 0.6586 | 0.1429 | 0.9056 | 0.03625 | 0 |

### Synthetic · 8 slots · live

| Write arm | Old cue ID | Old clean MSE | Rare old MSE | Min spacing / initial | Distant mass / row | Mean spacing / initial | Incoming MSE reduction | Swaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hard | 0.875 | 0.3765 | 0.0005763 | 4.19 | 0 | 1.618 | 2.359 | 14.67 |
| Legacy soft | 0.5417 | 2.568 | 0.0009817 | 0.01396 | 0.007069 | 1.953 | 3.396 | 92 |
| Augmented soft | 0.9167 | 0.5516 | 0.0009686 | 4.27 | 1.76e-06 | 1.61 | 2.546 | 61 |
| Gated | 0.8333 | 0.7138 | 0.0006459 | 3.1 | 3.068e-14 | 1.695 | 2.36 | 28.67 |
| Gated + cutoff | 0.875 | 0.4959 | 0.0006448 | 4.184 | 0 | 1.614 | 2.393 | 22.33 |
| Gated + retention | 0.8333 | 0.7138 | 0.0006459 | 3.1 | 3.069e-14 | 1.695 | 2.36 | 28.67 |
| Soft + retention | 0.8333 | 0.7536 | 0.2021 | 3.22 | 1.481e-06 | 1.581 | 2.64 | 37.67 |

## Enrolled-pattern retention

### MNIST · 80 slots · frozen

| Write arm | Clean ID | Occluded ID | Erasure ID | Gaussian ID | Impulse ID | Inside occlusion | Mean spacing / initial | Incoming MSE reduction | Swaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hard | 0.7042 | 0.5333 | 0.55 | 0.7 | 0.6792 | 0.0758 | 0.7529 | 0.01063 | 0 |
| Legacy soft | 1 | 0.9833 | 0.9875 | 1 | 1 | 0.004981 | 0.9995 | 6.573e-07 | 0 |
| Augmented soft | 0.9958 | 0.9583 | 0.975 | 0.9958 | 0.9917 | 0.008916 | 0.9746 | 5.379e-05 | 0 |
| Gated | 1 | 0.9833 | 0.9875 | 1 | 0.9958 | 0.00502 | 1 | -8.666e-14 | 0 |
| Gated + cutoff | 1 | 0.9833 | 0.9875 | 1 | 0.9958 | 0.00502 | 1 | 0 | 0 |
| Gated + retention | 1 | 0.9833 | 0.9875 | 1 | 0.9958 | 0.00502 | 1 | -8.666e-14 | 0 |
| Soft + retention | 0.9958 | 0.9583 | 0.975 | 0.9958 | 0.9917 | 0.008916 | 0.9746 | 5.379e-05 | 0 |

### MNIST · 80 slots · live

| Write arm | Clean ID | Occluded ID | Erasure ID | Gaussian ID | Impulse ID | Inside occlusion | Mean spacing / initial | Incoming MSE reduction | Swaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hard | 0.3083 | 0.2292 | 0.2458 | 0.3042 | 0.3208 | 0.09335 | 1.03 | 0.01086 | 64 |
| Legacy soft | 0.4625 | 0.4458 | 0.4375 | 0.4667 | 0.4542 | 0.06452 | 1.096 | 0.001912 | 64 |
| Augmented soft | 0.5083 | 0.4708 | 0.4833 | 0.5167 | 0.5 | 0.05497 | 1.07 | 0.002092 | 64 |
| Gated | 0.3292 | 0.3083 | 0.2792 | 0.3583 | 0.3708 | 0.09965 | 1.145 | 0.00113 | 64 |
| Gated + cutoff | 0.3125 | 0.2875 | 0.2625 | 0.3458 | 0.3583 | 0.1003 | 1.147 | 0.001141 | 64 |
| Gated + retention | 0.3292 | 0.3083 | 0.2792 | 0.3583 | 0.3708 | 0.09965 | 1.145 | 0.00113 | 64 |
| Soft + retention | 0.3208 | 0.3125 | 0.2917 | 0.35 | 0.3917 | 0.09716 | 1.133 | 0.001375 | 64 |

## Compressed image memory

### Fashion · 32 slots · live

| Write arm | Clean MSE | Occluded MSE | Inside occlusion | Missing FG recovered | False FG | Old ID | Mean spacing / initial | Incoming MSE reduction | Swaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hard | 0.03796 | 0.0513 | 0.08318 | 0.3897 | 0.02861 | 0.2708 | 1.124 | 0.005482 | 190 |
| Legacy soft | 0.03802 | 0.05084 | 0.08224 | 0.433 | 0.03018 | 0.2708 | 1.125 | 0.005297 | 182.3 |
| Augmented soft | 0.03953 | 0.05121 | 0.07967 | 0.4778 | 0.03562 | 0.2083 | 1.103 | 0.004985 | 195 |
| Gated | 0.04177 | 0.05361 | 0.08191 | 0.4497 | 0.03363 | 0.2604 | 1.2 | 0.0008782 | 125 |
| Gated + cutoff | 0.04138 | 0.05248 | 0.07974 | 0.4631 | 0.03512 | 0.2292 | 1.207 | 0.0008505 | 141 |
| Gated + retention | 0.04124 | 0.05292 | 0.08127 | 0.4858 | 0.03586 | 0.2188 | 1.179 | 0.0009328 | 123.3 |
| Soft + retention | 0.05422 | 0.0664 | 0.104 | 0.4754 | 0.0576 | 0.3646 | 1.228 | 0.0008788 | 141.3 |

### Fashion · 80 slots · frozen

| Write arm | Clean MSE | Occluded MSE | Inside occlusion | Missing FG recovered | False FG | Old ID | Mean spacing / initial | Incoming MSE reduction | Swaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hard | 0.02688 | 0.0422 | 0.07415 | 0.4584 | 0.02842 | 0.2583 | 0.8641 | 0.005385 | 0 |
| Legacy soft | 0.0272 | 0.04174 | 0.07328 | 0.396 | 0.0266 | 0.2083 | 0.8132 | 0.004219 | 0 |
| Augmented soft | 0.02947 | 0.04318 | 0.07147 | 0.43 | 0.02649 | 0.175 | 0.7754 | 0.003356 | 0 |
| Gated | 0.03423 | 0.04738 | 0.07744 | 0.4794 | 0.03558 | 0.6583 | 0.9151 | 0.0001689 | 0 |
| Gated + cutoff | 0.03636 | 0.04989 | 0.08265 | 0.4756 | 0.03839 | 0.75 | 0.9412 | 0.0001098 | 0 |
| Gated + retention | 0.03603 | 0.04952 | 0.08228 | 0.4567 | 0.03956 | 0.7542 | 0.9438 | 6.998e-05 | 0 |
| Soft + retention | 0.04274 | 0.05616 | 0.09634 | 0.4665 | 0.05214 | 0.8917 | 1 | 0 | 0 |

### Fashion · 80 slots · live

| Write arm | Clean MSE | Occluded MSE | Inside occlusion | Missing FG recovered | False FG | Old ID | Mean spacing / initial | Incoming MSE reduction | Swaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hard | 0.03593 | 0.04993 | 0.08285 | 0.4025 | 0.03276 | 0.1292 | 1.196 | 0.005929 | 230.3 |
| Legacy soft | 0.03683 | 0.05119 | 0.08656 | 0.4097 | 0.03089 | 0.1333 | 1.188 | 0.005342 | 222.7 |
| Augmented soft | 0.03781 | 0.05171 | 0.08503 | 0.4565 | 0.03403 | 0.1083 | 1.162 | 0.00458 | 233.7 |
| Gated | 0.04069 | 0.05487 | 0.09076 | 0.5158 | 0.04518 | 0.1208 | 1.244 | 0.001396 | 180.7 |
| Gated + cutoff | 0.04171 | 0.05509 | 0.09169 | 0.4575 | 0.03974 | 0.125 | 1.254 | 0.001519 | 187 |
| Gated + retention | 0.04125 | 0.05554 | 0.09237 | 0.4796 | 0.04272 | 0.1125 | 1.243 | 0.001478 | 182.7 |
| Soft + retention | 0.05145 | 0.06595 | 0.1128 | 0.4541 | 0.05393 | 0.1583 | 1.263 | 0.001327 | 188.7 |

### MNIST · 32 slots · live

| Write arm | Clean MSE | Occluded MSE | Inside occlusion | Missing FG recovered | False FG | Old ID | Mean spacing / initial | Incoming MSE reduction | Swaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hard | 0.04693 | 0.05004 | 0.09994 | 0.4313 | 0.03454 | 0.3229 | 0.9854 | 0.007049 | 233 |
| Legacy soft | 0.04698 | 0.05032 | 0.101 | 0.4401 | 0.0353 | 0.2917 | 0.9807 | 0.007053 | 233 |
| Augmented soft | 0.04973 | 0.05269 | 0.1029 | 0.4014 | 0.03326 | 0.2188 | 0.9738 | 0.006503 | 234.7 |
| Gated | 0.0548 | 0.05721 | 0.1094 | 0.347 | 0.03223 | 0.1771 | 1.155 | 0.001752 | 119.7 |
| Gated + cutoff | 0.05898 | 0.06114 | 0.1141 | 0.2614 | 0.02462 | 0.09375 | 1.178 | 0.001825 | 152.3 |
| Gated + retention | 0.05794 | 0.06165 | 0.1227 | 0.3563 | 0.03946 | 0.2812 | 1.145 | 0.001964 | 162.3 |
| Soft + retention | 0.06035 | 0.06635 | 0.1417 | 0.3423 | 0.04257 | 0.3542 | 1.161 | 0.00163 | 188.7 |

### MNIST · 80 slots · frozen

| Write arm | Clean MSE | Occluded MSE | Inside occlusion | Missing FG recovered | False FG | Old ID | Mean spacing / initial | Incoming MSE reduction | Swaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hard | 0.03654 | 0.04317 | 0.09375 | 0.4218 | 0.02647 | 0.3417 | 0.6952 | 0.007476 | 0 |
| Legacy soft | 0.0364 | 0.04205 | 0.09186 | 0.476 | 0.03011 | 0.4458 | 0.6674 | 0.006436 | 0 |
| Augmented soft | 0.03689 | 0.04337 | 0.09338 | 0.4215 | 0.0265 | 0.4333 | 0.6455 | 0.005303 | 0 |
| Gated | 0.04276 | 0.04749 | 0.09868 | 0.4223 | 0.03017 | 0.7375 | 0.8348 | 0.0002985 | 0 |
| Gated + cutoff | 0.04902 | 0.05339 | 0.1108 | 0.3886 | 0.0319 | 0.8625 | 0.9313 | 0.0001828 | 0 |
| Gated + retention | 0.04754 | 0.05353 | 0.1158 | 0.4033 | 0.0336 | 0.8292 | 0.889 | 0.0003475 | 0 |
| Soft + retention | 0.0593 | 0.06757 | 0.1525 | 0.3832 | 0.04124 | 0.9833 | 1 | 0 | 0 |

### MNIST · 80 slots · live

| Write arm | Clean MSE | Occluded MSE | Inside occlusion | Missing FG recovered | False FG | Old ID | Mean spacing / initial | Incoming MSE reduction | Swaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hard | 0.04253 | 0.04657 | 0.09564 | 0.4451 | 0.03226 | 0.2333 | 1.019 | 0.008487 | 235 |
| Legacy soft | 0.04773 | 0.05118 | 0.1026 | 0.4264 | 0.03484 | 0.15 | 1.107 | 0.007347 | 235 |
| Augmented soft | 0.04829 | 0.05166 | 0.1024 | 0.4134 | 0.03343 | 0.1292 | 1.027 | 0.006625 | 235 |
| Gated | 0.05408 | 0.05662 | 0.1087 | 0.338 | 0.02956 | 0.07083 | 1.178 | 0.001634 | 176 |
| Gated + cutoff | 0.05738 | 0.06016 | 0.1146 | 0.2922 | 0.02782 | 0.06667 | 1.192 | 0.001587 | 189.7 |
| Gated + retention | 0.05436 | 0.05692 | 0.1092 | 0.3178 | 0.02783 | 0.09583 | 1.181 | 0.001653 | 183.7 |
| Soft + retention | 0.05699 | 0.06395 | 0.1406 | 0.3489 | 0.04209 | 0.25 | 1.189 | 0.001198 | 204 |

## Learning encoder

### MNIST · 80 slots · frozen

| Write arm | Clean hidden MSE | Damaged hidden MSE | Original cue ID | Current anchor ID | Damaged classifier accuracy | Bypass accuracy | Mean spacing / initial | Incoming MSE reduction | Swaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hard | 3.563 | 3.821 | 0.8083 | 0.0875 | 0.5127 | 0.7796 | 12.97 | 0.1536 | 0 |
| Legacy soft | 5.559 | 5.729 | 0.8625 | 0.05 | 0.4079 | 0.7796 | 7.133 | 0.08214 | 0 |
| Augmented soft | 5.007 | 5.129 | 0.9083 | 0.04583 | 0.3128 | 0.7796 | 6.319 | 0.1263 | 0 |
| Gated | 12.19 | 12.21 | 1 | 0.01667 | 0.139 | 0.7796 | 0.9999 | -1.209e-07 | 0 |
| Gated + cutoff | 12.19 | 12.21 | 1 | 0.01667 | 0.139 | 0.7796 | 0.9999 | -7.561e-08 | 0 |
| Gated + retention | 12.19 | 12.21 | 1 | 0.01667 | 0.139 | 0.7796 | 0.9999 | -1.209e-07 | 0 |
| Soft + retention | 12.19 | 12.21 | 1 | 0.01667 | 0.139 | 0.7796 | 1 | 0 | 0 |

### MNIST · 80 slots · live

| Write arm | Clean hidden MSE | Damaged hidden MSE | Original cue ID | Current anchor ID | Damaged classifier accuracy | Bypass accuracy | Mean spacing / initial | Incoming MSE reduction | Swaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hard | 1.558 | 3.152 | 0.0125 | 0.45 | 0.6676 | 0.7796 | 91.82 | 0.2141 | 96 |
| Legacy soft | 1.753 | 3.215 | 0.0125 | 0.3375 | 0.6654 | 0.7796 | 77.93 | 0.1502 | 96 |
| Augmented soft | 1.639 | 3.222 | 0.0125 | 0.375 | 0.6507 | 0.7796 | 85.52 | 0.1356 | 96 |
| Gated | 1.981 | 3.699 | 0.0125 | 0.3875 | 0.6413 | 0.7796 | 97.34 | 0.07506 | 96 |
| Gated + cutoff | 1.913 | 3.59 | 0.0125 | 0.3708 | 0.6383 | 0.7796 | 95.79 | 0.0951 | 96 |
| Gated + retention | 2.001 | 3.735 | 0.0125 | 0.3792 | 0.6755 | 0.7796 | 95.72 | 0.0774 | 96 |
| Soft + retention | 2.306 | 4.122 | 0.0125 | 0.3792 | 0.6338 | 0.7796 | 97.39 | 0.05792 | 96 |

## Isolated weak-evidence probe

Two fixed slots with identical starting states within each seed. The distant cue gives the closer slot compatibility 0.001. Each column starts from fresh enrollment. Movement is maximum slot displacement in per-coordinate RMS.

| Write arm | One distant cue, mass at strongest slot | One distant cue, movement | 128 copies, mass at strongest slot | 128 copies, movement |
|---|---:|---:|---:|---:|
| Hard | 1 | 0.86152 | 128 | 1.7097 |
| Legacy soft | 0.99995 | 0.8615 | 127.99 | 1.7097 |
| Augmented soft | 1 | 0.86152 | 128 | 1.7097 |
| Gated | 0.001 | 0 | 0.128 | 0.19552 |
| Gated + cutoff | 0 | 0 | 0 | 0 |
| Gated + retention | 0.001 | 0 | 0.128 | 0.19552 |
| Soft + retention | 1 | 0 | 128 | 0 |

## Runtime and state

Seconds per full MNIST run with capacity 80 and live replacement. Write timing includes creation of requested audit tensors. Scoring covers both enrolled and official test cues. Jobs ran concurrently on CPU, so times are descriptive.

| Write arm | Write seconds | Scoring seconds | Persistent tensor bytes | Mean cumulative slot RMS movement | Mean unassigned mass | Rejected proposals |
|---|---:|---:|---:|---:|---:|---:|
| Hard | 2.566 | 3.161 | 5.03e+05 | 3.478 | 0 | 0 |
| Legacy soft | 3.793 | 3.341 | 5.03e+05 | 1.952 | 0 | 0 |
| Augmented soft | 4.657 | 3.153 | 5.037e+05 | 1.255 | 6.624e-17 | 0 |
| Gated | 4.492 | 3.18 | 5.037e+05 | 0.08862 | 0.5148 | 0 |
| Gated + cutoff | 4.554 | 3.223 | 5.037e+05 | 0.04661 | 0.5883 | 0 |
| Gated + retention | 10.01 | 3.144 | 5.037e+05 | 0.08146 | 0.5271 | 4.667 |
| Soft + retention | 10.03 | 3.252 | 5.037e+05 | 0 | 6.715e-17 | 235 |

![Synthetic prototype trajectories, write responsibilities and historical recall](prototype_evolution.png)

![Enrolled MNIST retention trajectory](enrolled_retention.png)

![First four enrolled MNIST digits and their retrieved patterns](enrolled_digits.png)
