# Spatial context vs. box-only baseline

## JAAD (5-fold CV by video, seeds=[0, 1, 2])

### Setting: All frames

| Model | win AUC | win BAcc | win F1 | ped AUC (pooled) | ped BAcc | AUC @1s | AUC @2s | AUC @3s | KO AUC (cue off) |
|---|---|---|---|---|---|---|---|---|---|
| Box (baseline) | 0.837 ± 0.037 | 0.763 ± 0.040 | 0.604 ± 0.042 | 0.928 ± 0.007 | 0.850 ± 0.012 | 0.559 ± 0.017 | 0.522 ± 0.047 | 0.423 ± 0.024 | – |
| Box + spatial (all 5) | 0.849 ± 0.047 | 0.767 ± 0.061 | 0.614 ± 0.052 | 0.927 ± 0.018 | 0.831 ± 0.032 | 0.541 ± 0.086 | 0.517 ± 0.091 | 0.445 ± 0.081 | 0.827 ± 0.030 |
| Box + road/sidewalk + dist | 0.847 ± 0.040 | 0.755 ± 0.038 | 0.610 ± 0.053 | 0.935 ± 0.005 | 0.830 ± 0.013 | 0.536 ± 0.069 | 0.518 ± 0.039 | 0.432 ± 0.025 | 0.831 ± 0.035 |
| Box + depth | 0.828 ± 0.029 | 0.734 ± 0.046 | 0.580 ± 0.050 | 0.922 ± 0.016 | 0.826 ± 0.028 | 0.499 ± 0.011 | 0.457 ± 0.067 | 0.344 ± 0.040 | 0.822 ± 0.027 |

Test pedestrians (Stay/Cross): all windows 81/493; @1s 20/135, @2s 12/64, @3s 7/26.

Paired change vs. baseline (same split & seed): **BS** win AUC +0.013 (wins 8/15), ped AUC -0.001 (wins 2/3), AUC@1s -0.018 (wins 1/3); **BS_road** win AUC +0.010 (wins 12/15), ped AUC +0.007 (wins 2/3), AUC@1s -0.023 (wins 2/3); **BS_depth** win AUC -0.009 (wins 5/15), ped AUC -0.006 (wins 2/3), AUC@1s -0.060 (wins 0/3)

### Setting: Before decision point

| Model | win AUC | win BAcc | win F1 | ped AUC (pooled) | ped BAcc | AUC @1s | AUC @2s | AUC @3s | KO AUC (cue off) |
|---|---|---|---|---|---|---|---|---|---|
| Box (baseline) | 0.762 ± 0.073 | 0.645 ± 0.093 | 0.586 ± 0.110 | 0.717 ± 0.019 | 0.581 ± 0.047 | 0.748 ± 0.021 | 0.750 ± 0.019 | 0.773 ± 0.019 | – |
| Box + spatial (all 5) | 0.779 ± 0.098 | 0.716 ± 0.099 | 0.613 ± 0.117 | 0.740 ± 0.028 | 0.687 ± 0.026 | 0.745 ± 0.048 | 0.725 ± 0.054 | 0.758 ± 0.038 | 0.781 ± 0.061 |
| Box + road/sidewalk + dist | 0.786 ± 0.095 | 0.692 ± 0.107 | 0.627 ± 0.108 | 0.759 ± 0.031 | 0.642 ± 0.013 | 0.768 ± 0.030 | 0.753 ± 0.059 | 0.782 ± 0.054 | 0.777 ± 0.072 |
| Box + depth | 0.742 ± 0.090 | 0.655 ± 0.108 | 0.584 ± 0.090 | 0.698 ± 0.027 | 0.595 ± 0.050 | 0.738 ± 0.038 | 0.733 ± 0.030 | 0.773 ± 0.049 | 0.755 ± 0.084 |

Test pedestrians (Stay/Cross): all windows 38/207; @1s 20/135, @2s 12/64, @3s 7/26.

Paired change vs. baseline (same split & seed): **BS** win AUC +0.017 (wins 9/15), ped AUC +0.023 (wins 3/3), AUC@1s -0.003 (wins 2/3); **BS_road** win AUC +0.024 (wins 10/15), ped AUC +0.042 (wins 3/3), AUC@1s +0.020 (wins 2/3); **BS_depth** win AUC -0.019 (wins 6/15), ped AUC -0.019 (wins 1/3), AUC@1s -0.010 (wins 1/3)


## PIE (official split, seeds=[0, 1, 2])

### Setting: All frames

| Model | win AUC | win BAcc | win F1 | ped AUC (pooled) | ped BAcc | AUC @1s | AUC @2s | AUC @3s | KO AUC (cue off) |
|---|---|---|---|---|---|---|---|---|---|
| Box (baseline) | 0.788 ± 0.015 | 0.701 ± 0.017 | 0.680 ± 0.019 | 0.933 ± 0.010 | 0.833 ± 0.029 | 0.859 ± 0.016 | 0.783 ± 0.022 | 0.738 ± 0.028 | – |
| Box + spatial (all 5) | 0.805 ± 0.005 | 0.709 ± 0.011 | 0.705 ± 0.007 | 0.936 ± 0.004 | 0.833 ± 0.023 | 0.859 ± 0.033 | 0.822 ± 0.022 | 0.780 ± 0.013 | 0.765 ± 0.016 |
| Box + road/sidewalk + dist | 0.767 ± 0.013 | 0.685 ± 0.013 | 0.667 ± 0.011 | 0.942 ± 0.005 | 0.837 ± 0.014 | 0.852 ± 0.018 | 0.784 ± 0.018 | 0.731 ± 0.023 | 0.766 ± 0.022 |
| Box + depth | 0.809 ± 0.003 | 0.709 ± 0.009 | 0.714 ± 0.014 | 0.931 ± 0.003 | 0.839 ± 0.016 | 0.876 ± 0.009 | 0.837 ± 0.004 | 0.791 ± 0.002 | 0.764 ± 0.004 |

Test pedestrians (Stay/Cross): all windows 363/207; @1s 330/163, @2s 293/143, @3s 261/127.

Paired change vs. baseline (same split & seed): **BS** win AUC +0.017 (wins 2/3), ped AUC +0.002 (wins 2/3), AUC@1s +0.000 (wins 1/3); **BS_road** win AUC -0.021 (wins 1/3), ped AUC +0.008 (wins 2/3), AUC@1s -0.007 (wins 1/3); **BS_depth** win AUC +0.021 (wins 3/3), ped AUC -0.002 (wins 1/3), AUC@1s +0.017 (wins 2/3)

### Setting: Before decision point

| Model | win AUC | win BAcc | win F1 | ped AUC (pooled) | ped BAcc | AUC @1s | AUC @2s | AUC @3s | KO AUC (cue off) |
|---|---|---|---|---|---|---|---|---|---|
| Box (baseline) | 0.639 ± 0.048 | 0.584 ± 0.024 | 0.581 ± 0.024 | 0.796 ± 0.043 | 0.682 ± 0.016 | 0.850 ± 0.057 | 0.761 ± 0.060 | 0.694 ± 0.054 | – |
| Box + spatial (all 5) | 0.693 ± 0.016 | 0.638 ± 0.016 | 0.630 ± 0.027 | 0.827 ± 0.016 | 0.729 ± 0.024 | 0.853 ± 0.016 | 0.782 ± 0.015 | 0.721 ± 0.012 | 0.594 ± 0.015 |
| Box + road/sidewalk + dist | 0.630 ± 0.069 | 0.583 ± 0.046 | 0.561 ± 0.055 | 0.800 ± 0.018 | 0.672 ± 0.044 | 0.837 ± 0.049 | 0.752 ± 0.082 | 0.674 ± 0.083 | 0.609 ± 0.069 |
| Box + depth | 0.675 ± 0.039 | 0.628 ± 0.050 | 0.620 ± 0.058 | 0.842 ± 0.014 | 0.732 ± 0.058 | 0.867 ± 0.014 | 0.766 ± 0.030 | 0.705 ± 0.062 | 0.581 ± 0.030 |

Test pedestrians (Stay/Cross): all windows 363/196; @1s 330/163, @2s 293/143, @3s 261/127.

Paired change vs. baseline (same split & seed): **BS** win AUC +0.053 (wins 3/3), ped AUC +0.031 (wins 3/3), AUC@1s +0.003 (wins 1/3); **BS_road** win AUC -0.009 (wins 1/3), ped AUC +0.004 (wins 2/3), AUC@1s -0.013 (wins 0/3); **BS_depth** win AUC +0.036 (wins 3/3), ped AUC +0.046 (wins 3/3), AUC@1s +0.017 (wins 2/3)

