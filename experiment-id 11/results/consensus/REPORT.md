# Cross-prototype consensus measurements

Tables are means of seeds 42, 43 and 44. Error is smaller-is-better. ID and recovered foreground are fractions. Each row in the CSV points to its underlying archive. [Synthetic per-seed data](synthetic_per_seed.csv) · [Real per-seed data](real_per_seed.csv) · [Design and interpretation](../../CONSENSUS.md)

## Frozen synthetic qualification

| Writer | Seed | Translation error reduction | Extra near disturbance / spacing² | Extra far disturbance / spacing² | Passed |
|---|---:|---:|---:|---:|---:|
| Consensus Q | 42 | 0.99926 | 7.1024e-06 | 1.2977e-09 | True |
| Consensus Q | 43 | 0.99923 | 5.1668e-06 | 1.6691e-10 | True |
| Consensus Q | 44 | 0.99924 | 4.7674e-06 | 1.6274e-11 | True |
| Consensus prediction | 42 | 0.99937 | 7.1024e-06 | 1.2977e-09 | True |
| Consensus prediction | 43 | 0.99936 | 5.1668e-06 | 1.6691e-10 | True |
| Consensus prediction | 44 | 0.99936 | 4.7674e-06 | 1.6274e-11 | True |

## Frozen synthetic banks

Post-warm-up mean per-coordinate tracking MSE relative to the stipulated true targets. In stationary-target cases this is disturbance. The secondary interaction was tested after the separate writers.

| Stream | Hard | Global soft | Original gate | Local innovation | Bounded local | Consensus Q | Consensus prediction | Uncertainty gate only | Prediction + Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| translation | 2.4686 | 2.2149 | 2.5402 | 0.014565 | 0.014565 | 0.0019171 | 0.0016262 | 2.5401 | 0.00097033 |
| local | 0.3057 | 0.2724 | 0.31776 | 0.0021583 | 0.0021583 | 0.31775 | 0.31775 | 0.31775 | 0.31775 |
| near | 0.011155 | 0.012535 | 0.0096547 | 0.28444 | 0.012564 | 0.0096622 | 0.0096622 | 0.0096622 | 0.0096622 |
| far | 0.07933 | 0.15465 | 6.5559e-05 | 0.18544 | 0.17835 | 6.556e-05 | 6.556e-05 | 6.556e-05 | 6.556e-05 |
| duplicates | 0.079469 | 0.15467 | 6.5559e-05 | 0.18545 | 0.17834 | 6.556e-05 | 6.556e-05 | 6.556e-05 | 6.556e-05 |
| coordinated | 0.001338 | 0.013598 | 0.00016215 | 2.5109 | 2.5109 | 2.5429 | 2.5744 | 0.00016263 | 2.5715 |
| stationary | 4.9849e-05 | 8.0582e-05 | 4.598e-05 | 0.00020231 | 0.00020231 | 4.6003e-05 | 4.6003e-05 | 4.6003e-05 | 4.6003e-05 |
| rotation | 0.76537 | 0.7335 | 0.77068 | 0.0014437 | 0.0014437 | 0.77065 | 0.77065 | 0.77065 | 0.77065 |
| scaling | 0.31406 | 0.21368 | 0.37421 | 0.0005732 | 0.0005732 | 0.37405 | 0.37405 | 0.37405 | 0.37405 |
| opposing | 2.47 | 2.2187 | 2.5417 | 0.014571 | 0.014571 | 0.56224 | 2.9474 | 2.5417 | 0.77306 |
| nonlinear | 0.34747 | 0.25886 | 0.37587 | 0.00066105 | 0.00066105 | 0.37583 | 0.37583 | 0.37583 | 0.37583 |
| abrupt | 0.76383 | 0.63884 | 0.81073 | 0.097659 | 0.10363 | 0.034288 | 0.077115 | 0.81073 | 0.033934 |
| reversal | 0.30956 | 0.26297 | 0.32264 | 0.026353 | 0.026353 | 0.0019348 | 0.003064 | 0.32263 | 0.0014846 |
| old_shift | 0.31556 | 0.26653 | 0.51478 | 0.075431 | 0.51455 | 0.51477 | 0.51477 | 0.51477 | 0.51477 |
| old_unrelated | 0.094289 | 0.14285 | 0.00041724 | 0.42217 | 0.00073744 | 0.00041739 | 0.00041739 | 0.00041739 | 0.00041739 |

## Live synthetic banks

Post-warm-up mean per-coordinate tracking MSE relative to the stipulated true targets. In stationary-target cases this is disturbance. The secondary interaction was tested after the separate writers.

| Stream | Hard | Global soft | Original gate | Local innovation | Bounded local | Consensus Q | Consensus prediction | Uncertainty gate only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| translation | 2.8753 | 2.5376 | 2.5766 | 0.014637 | 0.014637 | 0.0018775 | 0.0016196 | 2.5765 |
| local | 0.6419 | 0.8752 | 0.63967 | 0.0021583 | 0.0021583 | 0.63967 | 0.63967 | 0.63967 |
| near | 0.17808 | 0.45512 | 0.18577 | 0.94669 | 0.9104 | 0.18599 | 0.18599 | 0.18599 |
| far | 0.37612 | 0.64138 | 0.37613 | 1.2344 | 1.0939 | 0.37613 | 0.37613 | 0.37613 |
| duplicates | 0.37606 | 0.64125 | 0.37606 | 1.2327 | 1.094 | 0.37606 | 0.37606 | 0.37606 |
| coordinated | 4.3665 | 3.687 | 4.171 | 2.503 | 2.503 | 2.5427 | 2.5756 | 4.171 |
| stationary | 4.9849e-05 | 8.0582e-05 | 4.598e-05 | 0.00020231 | 0.00020231 | 4.6003e-05 | 4.6003e-05 | 4.6003e-05 |
| rotation | 1.774 | 1.3681 | 1.8544 | 0.0015522 | 0.0015522 | 1.8551 | 1.8551 | 1.8551 |
| scaling | 0.19224 | 0.12353 | 0.26421 | 0.00057533 | 0.00057533 | 0.26406 | 0.26406 | 0.26406 |
| opposing | 7.0331 | 7.076 | 8.6071 | 0.015456 | 0.015456 | 5.5105 | 5.8386 | 8.6063 |
| nonlinear | 0.26723 | 0.24064 | 0.26501 | 0.00066588 | 0.00066588 | 0.26434 | 0.26434 | 0.26434 |
| abrupt | 3.5501 | 3.6929 | 2.4655 | 0.63118 | 0.6356 | 0.7433 | 0.19284 | 2.4655 |
| reversal | 3.0024 | 1.6306 | 1.8084 | 0.025074 | 0.025074 | 0.0019023 | 0.0032674 | 1.8083 |
| old_shift | 2.9807 | 2.9806 | 2.981 | 2.704 | 2.9838 | 2.981 | 2.981 | 2.981 |
| old_unrelated | 2.4665 | 2.4668 | 2.4666 | 2.7337 | 2.47 | 2.4666 | 2.4666 | 2.4666 |

## Held target after translation

Maximum positive signed displacement past the target on the plateau, projected onto the translation direction. The forced-replay control feeds back the last moving-batch forecast at every plateau step.

| Seed | Ordinary prediction | Forced repeated forecast | Soft supported slots on duplicate cue | Distinct supported slots | Naive soft gate accepted |
|---|---:|---:|---:|---:|---:|
| 42 | 0.069016 | 0.54761 | 8 | 0 | True |
| 43 | 0.058172 | 0.35481 | 8 | 0 | True |
| 44 | 0.078479 | 0.53125 | 8 | 0 | True |

For an abrupt shared jump, the following columns use all post-jump steps with fixed slots. Positive overshoot is signed distance beyond the new target along the jump direction.

| Writer | Mean tracking MSE | Maximum positive overshoot |
|---|---:|---:|
| Hard | 0.76383 | 0 |
| Global soft | 0.63884 | 0 |
| Original gate | 0.81073 | 0 |
| Local innovation | 0.097659 | 0.0094428 |
| Bounded local | 0.10363 | 0.0095088 |
| Consensus Q | 0.034288 | 0.012411 |
| Consensus prediction | 0.077115 | 1.7488 |
| Uncertainty gate only | 0.81073 | 0 |
| Prediction + Q | 0.033934 | 0.34627 |

## Episodic recall

### mnist, capacity 80, frozen

| Writer | All occluded ID | Surviving slots | Survivor ID | Evicted ID | Clean ID | Supported fraction | Forecasts accepted |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hard | 0.53333 | 80 | 0.53333 | — | 0.70417 | — | — |
| Global soft | 0.95833 | 80 | 0.95833 | — | 0.99583 | — | — |
| Original gate | 0.98333 | 80 | 0.98333 | — | 1 | — | — |
| Local innovation | 0.375 | 80 | 0.375 | — | 0.50833 | — | — |
| Bounded local | 0.375 | 80 | 0.375 | — | 0.50833 | — | — |
| Consensus Q | 0.98333 | 80 | 0.98333 | — | 1 | 0.001872 | 0 |
| Consensus prediction | 0.98333 | 80 | 0.98333 | — | 1 | 0.001872 | 0 |
| Uncertainty gate only | 0.98333 | 80 | 0.98333 | — | 1 | — | — |

### mnist, capacity 80, live

| Writer | All occluded ID | Surviving slots | Survivor ID | Evicted ID | Clean ID | Supported fraction | Forecasts accepted |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hard | 0.22917 | 19.333 | 0.44825 | 0.15947 | 0.30833 | — | — |
| Global soft | 0.47083 | 36.333 | 0.95393 | 0.068734 | 0.50833 | — | — |
| Original gate | 0.30833 | 19.667 | 0.98333 | 0.08816 | 0.32917 | — | — |
| Local innovation | 0.25 | 23.667 | 0.37623 | 0.19468 | 0.31667 | — | — |
| Bounded local | 0.25 | 23.667 | 0.37623 | 0.19468 | 0.31667 | — | — |
| Consensus Q | 0.2875 | 19 | 0.98148 | 0.071135 | 0.31667 | 0.012621 | 0 |
| Consensus prediction | 0.2875 | 19 | 0.98148 | 0.071135 | 0.31667 | 0.012621 | 0 |
| Uncertainty gate only | 0.2875 | 19 | 0.98148 | 0.071135 | 0.31667 | — | — |

## Standalone image memory

### fashion, capacity 32, frozen

| Writer | Clean MSE | Inside occlusion MSE | Recovered FG | False FG | Enrolled ID | Supported fraction | Forecasts accepted |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hard | 0.030978 | 0.073391 | 0.45634 | 0.028752 | 0.3125 | — | — |
| Global soft | 0.032068 | 0.071976 | 0.41011 | 0.026438 | 0.32292 | — | — |
| Original gate | 0.036375 | 0.075188 | 0.43298 | 0.030216 | 0.58333 | — | — |
| Local innovation | 0.032816 | 0.074697 | 0.40958 | 0.02843 | 0.3125 | — | — |
| Bounded local | 0.032816 | 0.074697 | 0.40958 | 0.02843 | 0.3125 | — | — |
| Consensus Q | 0.035644 | 0.07415 | 0.4489 | 0.03171 | 0.54167 | 0.16254 | 0 |
| Consensus prediction | 0.035644 | 0.07415 | 0.4489 | 0.03171 | 0.54167 | 0.16254 | 0 |
| Uncertainty gate only | 0.035644 | 0.07415 | 0.4489 | 0.03171 | 0.54167 | — | — |

### fashion, capacity 32, live

| Writer | Clean MSE | Inside occlusion MSE | Recovered FG | False FG | Enrolled ID | Supported fraction | Forecasts accepted |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hard | 0.037958 | 0.083181 | 0.38972 | 0.028609 | 0.27083 | — | — |
| Global soft | 0.039531 | 0.079669 | 0.4778 | 0.035625 | 0.20833 | — | — |
| Original gate | 0.041768 | 0.081914 | 0.44968 | 0.033629 | 0.26042 | — | — |
| Local innovation | 0.037468 | 0.079242 | 0.43301 | 0.032738 | 0.22917 | — | — |
| Bounded local | 0.037623 | 0.079305 | 0.42794 | 0.032856 | 0.22917 | — | — |
| Consensus Q | 0.041441 | 0.082622 | 0.4616 | 0.03486 | 0.28125 | 0.19734 | 0 |
| Consensus prediction | 0.041441 | 0.082622 | 0.4616 | 0.03486 | 0.28125 | 0.19734 | 0 |
| Uncertainty gate only | 0.041441 | 0.082622 | 0.4616 | 0.03486 | 0.28125 | — | — |

### fashion, capacity 80, frozen

| Writer | Clean MSE | Inside occlusion MSE | Recovered FG | False FG | Enrolled ID | Supported fraction | Forecasts accepted |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hard | 0.026885 | 0.074149 | 0.45841 | 0.028423 | 0.25833 | — | — |
| Global soft | 0.029473 | 0.071465 | 0.42997 | 0.026494 | 0.175 | — | — |
| Original gate | 0.034227 | 0.077443 | 0.47943 | 0.035583 | 0.65833 | — | — |
| Local innovation | 0.029984 | 0.073372 | 0.39191 | 0.027029 | 0.17083 | — | — |
| Bounded local | 0.029984 | 0.073372 | 0.39191 | 0.027029 | 0.17083 | — | — |
| Consensus Q | 0.033521 | 0.076089 | 0.47296 | 0.033964 | 0.63333 | 0.022482 | 0 |
| Consensus prediction | 0.033521 | 0.076089 | 0.47296 | 0.033964 | 0.63333 | 0.022482 | 0 |
| Uncertainty gate only | 0.033521 | 0.076089 | 0.47296 | 0.033964 | 0.63333 | — | — |

### fashion, capacity 80, live

| Writer | Clean MSE | Inside occlusion MSE | Recovered FG | False FG | Enrolled ID | Supported fraction | Forecasts accepted |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hard | 0.035927 | 0.082847 | 0.40249 | 0.032763 | 0.12917 | — | — |
| Global soft | 0.037812 | 0.085027 | 0.45655 | 0.034028 | 0.10833 | — | — |
| Original gate | 0.040692 | 0.090764 | 0.51575 | 0.045176 | 0.12083 | — | — |
| Local innovation | 0.033347 | 0.079075 | 0.44394 | 0.031506 | 0.13333 | — | — |
| Bounded local | 0.034081 | 0.080646 | 0.43434 | 0.032192 | 0.125 | — | — |
| Consensus Q | 0.040574 | 0.091392 | 0.46239 | 0.037279 | 0.10833 | 0.051613 | 0 |
| Consensus prediction | 0.040574 | 0.091392 | 0.46239 | 0.037279 | 0.10833 | 0.051613 | 0 |
| Uncertainty gate only | 0.040574 | 0.091392 | 0.46239 | 0.037279 | 0.10833 | — | — |

### mnist, capacity 32, frozen

| Writer | Clean MSE | Inside occlusion MSE | Recovered FG | False FG | Enrolled ID | Supported fraction | Forecasts accepted |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hard | 0.040696 | 0.093122 | 0.42526 | 0.028243 | 0.45833 | — | — |
| Global soft | 0.040908 | 0.093181 | 0.4389 | 0.029951 | 0.39583 | — | — |
| Original gate | 0.044374 | 0.097672 | 0.45202 | 0.034481 | 0.65625 | — | — |
| Local innovation | 0.041727 | 0.094413 | 0.48259 | 0.035119 | 0.44792 | — | — |
| Bounded local | 0.041727 | 0.094413 | 0.48259 | 0.035119 | 0.44792 | — | — |
| Consensus Q | 0.044285 | 0.097978 | 0.43557 | 0.032621 | 0.65625 | 0.38918 | 0 |
| Consensus prediction | 0.044285 | 0.097978 | 0.43557 | 0.032621 | 0.65625 | 0.38918 | 0 |
| Uncertainty gate only | 0.044285 | 0.097978 | 0.43557 | 0.032621 | 0.65625 | — | — |

### mnist, capacity 32, live

| Writer | Clean MSE | Inside occlusion MSE | Recovered FG | False FG | Enrolled ID | Supported fraction | Forecasts accepted |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hard | 0.046931 | 0.099941 | 0.43129 | 0.034544 | 0.32292 | — | — |
| Global soft | 0.049725 | 0.10293 | 0.40139 | 0.033263 | 0.21875 | — | — |
| Original gate | 0.054801 | 0.1094 | 0.34697 | 0.032232 | 0.17708 | — | — |
| Local innovation | 0.045194 | 0.098155 | 0.40192 | 0.030088 | 0.29167 | — | — |
| Bounded local | 0.045194 | 0.098155 | 0.40192 | 0.030088 | 0.29167 | — | — |
| Consensus Q | 0.05467 | 0.10916 | 0.35013 | 0.032239 | 0.17708 | 0.061082 | 0 |
| Consensus prediction | 0.05467 | 0.10916 | 0.35013 | 0.032239 | 0.17708 | 0.061082 | 0 |
| Uncertainty gate only | 0.05467 | 0.10916 | 0.35013 | 0.032239 | 0.17708 | — | — |

### mnist, capacity 80, frozen

| Writer | Clean MSE | Inside occlusion MSE | Recovered FG | False FG | Enrolled ID | Supported fraction | Forecasts accepted |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hard | 0.036542 | 0.093748 | 0.42184 | 0.026465 | 0.34167 | — | — |
| Global soft | 0.036889 | 0.093381 | 0.42147 | 0.026497 | 0.43333 | — | — |
| Original gate | 0.042756 | 0.098679 | 0.42232 | 0.030167 | 0.7375 | — | — |
| Local innovation | 0.037822 | 0.095618 | 0.44145 | 0.029325 | 0.37917 | — | — |
| Bounded local | 0.037822 | 0.095618 | 0.44145 | 0.029325 | 0.37917 | — | — |
| Consensus Q | 0.042171 | 0.097255 | 0.41231 | 0.028224 | 0.70833 | 0.04133 | 0 |
| Consensus prediction | 0.042171 | 0.097255 | 0.41231 | 0.028224 | 0.70833 | 0.04133 | 0 |
| Uncertainty gate only | 0.042171 | 0.097255 | 0.41231 | 0.028224 | 0.70833 | — | — |

### mnist, capacity 80, live

| Writer | Clean MSE | Inside occlusion MSE | Recovered FG | False FG | Enrolled ID | Supported fraction | Forecasts accepted |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hard | 0.042528 | 0.095638 | 0.44508 | 0.032263 | 0.23333 | — | — |
| Global soft | 0.048288 | 0.10243 | 0.41345 | 0.033432 | 0.12917 | — | — |
| Original gate | 0.054082 | 0.10871 | 0.338 | 0.029565 | 0.070833 | — | — |
| Local innovation | 0.039728 | 0.09602 | 0.41499 | 0.028149 | 0.30417 | — | — |
| Bounded local | 0.039728 | 0.09602 | 0.41499 | 0.028149 | 0.30417 | — | — |
| Consensus Q | 0.053881 | 0.10843 | 0.33233 | 0.028774 | 0.070833 | 0.018582 | 0 |
| Consensus prediction | 0.053881 | 0.10843 | 0.33233 | 0.028774 | 0.070833 | 0.018582 | 0 |
| Uncertainty gate only | 0.053881 | 0.10843 | 0.33233 | 0.028774 | 0.070833 | — | — |

## Learning encoders

### autoencoder, capacity 80, frozen

| Writer | Original anchor ID | Current anchor MSE | Clean task | Damaged task | Bypass clean | Bypass damaged | Supported fraction | Forecasts accepted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hard | 0.91667 | 0.5287 | 0.065172 | 0.065172 | 0.062359 | 0.071309 | — | — |
| Global soft | 0.95417 | 0.52826 | 0.065167 | 0.065167 | 0.062359 | 0.071309 | — | — |
| Original gate | 1 | 13.918 | 0.20452 | 0.20471 | 0.062359 | 0.071309 | — | — |
| Local innovation | 0.9625 | 0.5461 | 0.065189 | 0.065189 | 0.062359 | 0.071309 | — | — |
| Bounded local | 0.9625 | 0.54582 | 0.065188 | 0.065188 | 0.062359 | 0.071309 | — | — |
| Consensus Q | 1 | 13.918 | 0.20452 | 0.20471 | 0.062359 | 0.071309 | 0.00017361 | 0 |
| Consensus prediction | 1 | 13.918 | 0.20452 | 0.20471 | 0.062359 | 0.071309 | 0.00017361 | 0 |
| Uncertainty gate only | 1 | 13.918 | 0.20452 | 0.20471 | 0.062359 | 0.071309 | — | — |

### autoencoder, capacity 80, live

| Writer | Original anchor ID | Current anchor MSE | Clean task | Damaged task | Bypass clean | Bypass damaged | Supported fraction | Forecasts accepted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hard | 0.0125 | 0.058523 | 0.062874 | 0.068336 | 0.062359 | 0.071309 | — | — |
| Global soft | 0.6875 | 0.13023 | 0.063448 | 0.067034 | 0.062359 | 0.071309 | — | — |
| Original gate | 0.0125 | 0.098811 | 0.062979 | 0.068702 | 0.062359 | 0.071309 | — | — |
| Local innovation | 0.57083 | 0.084431 | 0.062958 | 0.06753 | 0.062359 | 0.071309 | — | — |
| Bounded local | 0.42917 | 0.080296 | 0.063174 | 0.068063 | 0.062359 | 0.071309 | — | — |
| Consensus Q | 0.0125 | 0.09115 | 0.062849 | 0.068774 | 0.062359 | 0.071309 | 0.00021701 | 0 |
| Consensus prediction | 0.0125 | 0.09115 | 0.062849 | 0.068774 | 0.062359 | 0.071309 | 0.00021701 | 0 |
| Uncertainty gate only | 0.0125 | 0.09115 | 0.062849 | 0.068774 | 0.062359 | 0.071309 | — | — |

### classification, capacity 80, frozen

| Writer | Original anchor ID | Current anchor MSE | Clean task | Damaged task | Bypass clean | Bypass damaged | Supported fraction | Forecasts accepted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hard | 0.80833 | 3.6236 | 0.54948 | 0.5127 | 0.86556 | 0.77962 | — | — |
| Global soft | 0.90833 | 5.3614 | 0.31706 | 0.31283 | 0.86556 | 0.77962 | — | — |
| Original gate | 1 | 12.921 | 0.14421 | 0.139 | 0.86556 | 0.77962 | — | — |
| Local innovation | 0.85833 | 3.8596 | 0.54427 | 0.52702 | 0.86556 | 0.77962 | — | — |
| Bounded local | 0.85833 | 4.0358 | 0.51107 | 0.49382 | 0.86556 | 0.77962 | — | — |
| Consensus Q | 1 | 12.921 | 0.14421 | 0.139 | 0.86556 | 0.77962 | 0.0060764 | 0 |
| Consensus prediction | 1 | 12.921 | 0.14421 | 0.139 | 0.86556 | 0.77962 | 0.0060764 | 0 |
| Uncertainty gate only | 1 | 12.921 | 0.14421 | 0.139 | 0.86556 | 0.77962 | — | — |

### classification, capacity 80, live

| Writer | Original anchor ID | Current anchor MSE | Clean task | Damaged task | Bypass clean | Bypass damaged | Supported fraction | Forecasts accepted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hard | 0.0125 | 1.3675 | 0.80501 | 0.66764 | 0.86556 | 0.77962 | — | — |
| Global soft | 0.0125 | 1.541 | 0.78092 | 0.65072 | 0.86556 | 0.77962 | — | — |
| Original gate | 0.0125 | 1.927 | 0.75944 | 0.64128 | 0.86556 | 0.77962 | — | — |
| Local innovation | 0.0125 | 1.4247 | 0.81055 | 0.69564 | 0.86556 | 0.77962 | — | — |
| Bounded local | 0.0125 | 1.5809 | 0.79167 | 0.63737 | 0.86556 | 0.77962 | — | — |
| Consensus Q | 0.0125 | 1.9869 | 0.75814 | 0.66569 | 0.86556 | 0.77962 | 0.024392 | 0 |
| Consensus prediction | 0.0125 | 1.9869 | 0.75814 | 0.66569 | 0.86556 | 0.77962 | 0.024392 | 0 |
| Uncertainty gate only | 0.0125 | 1.9869 | 0.75814 | 0.66569 | 0.86556 | 0.77962 | — | — |

## Threshold sensitivity

Training seeds 201–203. Each entry gives the lowest and highest balanced error among the grid settings sharing that value. [Complete grid](validation.json)

| confidence | Best error | Worst error |
|---|---:|---:|
| 0.55 | 0.125 | 0.27381 |
| 0.8 | 0.083333 | 0.24405 |
| 0.95 | 0.083333 | 0.24405 |

| min_distinct | Best error | Worst error |
|---|---:|---:|
| 2 | 0.083333 | 0.27381 |
| 4 | 0.125 | 0.26786 |

| min_fraction | Best error | Worst error |
|---|---:|---:|
| 0.375 | 0.15476 | 0.27381 |
| 0.625 | 0.083333 | 0.20238 |

| min_power | Best error | Worst error |
|---|---:|---:|
| 0.02 | 0.125 | 0.27381 |
| 0.15 | 0.083333 | 0.24405 |

| max_rho | Best error | Worst error |
|---|---:|---:|
| 0.15 | 0.125 | 0.24405 |
| 0.65 | 0.083333 | 0.27381 |

On fresh official MNIST training batches, a fixed 80-slot bank produced the following independent support. This diagnostic did not change the selected settings. [All calibration batches](image_support_validation.json)

| Batch | Confidence | Quorum fraction | Mean supported fraction | Max supported fraction | Accepted / batches |
|---|---:|---:|---:|---:|---:|
| 64 | 0.55 | 0.375 | 0.068099 | 0.1375 | 0/96 |
| 64 | 0.55 | 0.625 | 0.068099 | 0.1375 | 0/96 |
| 64 | 0.8 | 0.375 | 0.01862 | 0.0625 | 0/96 |
| 64 | 0.8 | 0.625 | 0.01862 | 0.0625 | 0/96 |
| 64 | 0.95 | 0.375 | 0.0042969 | 0.025 | 0/96 |
| 64 | 0.95 | 0.625 | 0.0042969 | 0.025 | 0/96 |
| 256 | 0.55 | 0.375 | 0.3651 | 0.425 | 0/24 |
| 256 | 0.55 | 0.625 | 0.3651 | 0.425 | 0/24 |
| 256 | 0.8 | 0.375 | 0.11771 | 0.2125 | 0/24 |
| 256 | 0.8 | 0.625 | 0.11771 | 0.2125 | 0/24 |
| 256 | 0.95 | 0.375 | 0.022396 | 0.0625 | 0/24 |
| 256 | 0.95 | 0.625 | 0.022396 | 0.0625 | 0/24 |

## Computational cost

One CPU write, 80 slots, 784 coordinates, 256 observations, float64, no returned diagnostics, frozen layout. Time is the median of seven unprofiled replays. Transient bytes are the allocator peak above the larger endpoint of a separate CPU memory timeline. [Timing samples and allocator totals](cost.json)

| Writer | Persistent tensor bytes | Transient CPU tensor bytes | Median write ms |
|---|---:|---:|---:|
| Hard | 503040 | 4825088 | 6.5282 |
| Global soft | 503680 | 5714824 | 14.141 |
| Original gate | 503680 | 5714824 | 14.658 |
| Local innovation | 1005440 | 6039968 | 17.463 |
| Bounded local | 1005440 | 6040608 | 16.456 |
| Consensus Q | 509952 | 10701296 | 30.964 |
| Consensus prediction | 509952 | 11208688 | 27.505 |

![Individual innovations, shared movement, support and disagreement](consensus_trajectory.png)

![Gain, uncertainty, compatibility, separation and retention](consensus_diagnostics.png)

![Episodic recall across five rehearsals and 4,096 distractors, with seed ranges](episodic_retention.png)
