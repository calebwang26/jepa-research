# Evaluation summary

Mean ± 95% CI over seeds (t-distribution). Planning success in %. Drift: error of the imagined note k steps ahead, divided by the spread of real notes (0 = perfect, 1 = no better than the average note); copy_last = always guessing the last real note. pdrift = the same drift in physical units, so arms with differently shaped notes share one ruler: a linear reader (fitted per run on the probe episodes) turns notes into cube position and yaw, scored on clips from other held-out episodes. pos_cm = read(imagined) vs the true cube position; pos_cm/reader = read(real note) vs truth, the reader's own floor; pos_self_cm and yaw_self_deg = read(imagined) vs read(real note), the imagination alone (yaw is secondary: it is read far less well than position). In short: pos_self_cm = how much the imagination drifts (used for the drift rule); pos_cm = how wrong the imagined cube position ends up (what a planner experiences); pos_cm/reader = how well position can be read from the notes at all.

| metric | cube-sigreg-idm (seeds 0,1,2) | cube-sigreg-idm-evo (seeds 0) | cube-sigreg-idm-evoveto (seeds 0) | cube-sigreg-idm-rs (seeds 0) | cube-sigreg-idm-sur (seeds 0) | cube-sigreg-none (seeds 0,1,2) | cube-sigreg-none-sur (seeds 1) | cube-sigreg-none-surleaky (seeds 0) | published quentinll/lewm-cube |
|---|---|---|---|---|---|---|---|---|---|
| plan/all/success | 78.5 ± 6.6 | 76.5 (n=1) | 77.5 (n=1) | 76.0 (n=1) | 73.0 (n=1) | 64.7 ± 8.0 | 67.5 (n=1) | 71.0 (n=1) | 60.0 (n=1) |
| plan/must_move/success | 65.6 ± 10.5 | 62.4 (n=1) | 64.0 (n=1) | 61.6 (n=1) | 56.8 (n=1) | 43.5 ± 12.8 | 48.0 (n=1) | 53.6 (n=1) | 36.0 (n=1) |
| plan/turn_needed/success | 61.1 ± 15.8 | 56.2 (n=1) | 58.3 (n=1) | 52.1 (n=1) | 52.1 (n=1) | 25.0 ± 9.0 | 29.2 (n=1) | 31.2 (n=1) | 20.8 (n=1) |
| plan/all/success_pose15 | 73.2 ± 8.3 | 73.5 (n=1) | 74.0 (n=1) | 73.0 (n=1) | 70.0 (n=1) | 60.2 ± 4.4 | 64.0 (n=1) | 64.5 (n=1) | 57.0 (n=1) |
| plan/must_move/success_pose15 | 57.9 ± 13.2 | 58.4 (n=1) | 59.2 (n=1) | 57.6 (n=1) | 52.8 (n=1) | 37.1 ± 7.0 | 43.2 (n=1) | 44.0 (n=1) | 32.0 (n=1) |
| plan/turn_needed/success_pose10 | 52.1 ± 13.7 | 52.1 (n=1) | 56.2 (n=1) | 45.8 (n=1) | 52.1 (n=1) | 14.6 ± 5.2 | 12.5 (n=1) | 18.8 (n=1) | 14.6 (n=1) |
| plan/turn_needed/success_pose15 | 53.5 ± 15.8 | 56.2 (n=1) | 56.2 (n=1) | 47.9 (n=1) | 52.1 (n=1) | 18.1 ± 3.0 | 20.8 (n=1) | 20.8 (n=1) | 16.7 (n=1) |
| plan/turn_needed/success_pose30 | 58.3 ± 13.7 | 56.2 (n=1) | 58.3 (n=1) | 52.1 (n=1) | 52.1 (n=1) | 22.9 ± 10.4 | 27.1 (n=1) | 29.2 (n=1) | 18.8 (n=1) |
| plan/turn_needed/yaw_err_end_median | 6.134 ± 2.479 | 5.809 (n=1) | 4.340 (n=1) | 6.914 (n=1) | 4.785 (n=1) | 14.150 ± 4.134 | 15.367 (n=1) | 14.830 (n=1) | 16.998 (n=1) |
| plan/turn_needed/yaw_err_start_median | 13.605 ± 0.000 | 13.605 (n=1) | 13.605 (n=1) | 13.605 (n=1) | 13.605 (n=1) | 13.605 ± 0.000 | 13.605 (n=1) | 13.605 (n=1) | 13.605 (n=1) |
| plan/turn_needed/yaw_err_end_mean | 9.894 ± 1.536 | 9.528 (n=1) | 9.606 (n=1) | 9.939 (n=1) | 8.230 (n=1) | 16.623 ± 2.197 | 18.760 (n=1) | 17.548 (n=1) | 19.807 (n=1) |
| plan/turn_needed/yaw_err_start_mean | 17.176 ± 0.000 | 17.176 (n=1) | 17.176 (n=1) | 17.176 (n=1) | 17.176 (n=1) | 17.176 ± 0.000 | 17.176 (n=1) | 17.176 (n=1) | 17.176 (n=1) |
| plan/turn_needed/yaw_err_halved | 55.6 ± 10.8 | 54.2 (n=1) | 62.5 (n=1) | 54.2 (n=1) | 58.3 (n=1) | 22.9 ± 13.7 | 22.9 (n=1) | 31.2 (n=1) | 29.2 (n=1) |
| probe/rotation_mean/linear | 0.622 ± 0.010 | 0.617 (n=1) | 0.617 (n=1) | 0.616 (n=1) | 0.653 (n=1) | 0.133 ± 0.018 | 0.249 (n=1) | 0.282 (n=1) | 0.103 (n=1) |
| probe/rotation_mean/knn | 0.558 ± 0.011 | 0.558 (n=1) | 0.559 (n=1) | 0.540 (n=1) | 0.592 (n=1) | -0.016 ± 0.028 | 0.097 (n=1) | 0.080 (n=1) | -0.169 (n=1) |
| probe/rotation_mean/trees | 0.583 ± 0.013 | 0.577 (n=1) | 0.575 (n=1) | 0.595 (n=1) | 0.612 (n=1) | 0.087 ± 0.036 | 0.174 (n=1) | 0.146 (n=1) | 0.015 (n=1) |
| probe/cube_pos_mean/linear | 0.996 ± 0.001 | 0.995 (n=1) | 0.995 (n=1) | 0.996 (n=1) | 0.996 (n=1) | 0.974 ± 0.007 | 0.985 (n=1) | 0.987 (n=1) | 0.991 (n=1) |
| probe/cube_pos_mean/trees | 0.976 ± 0.003 | 0.975 (n=1) | 0.974 (n=1) | 0.973 (n=1) | 0.982 (n=1) | 0.964 ± 0.002 | 0.974 (n=1) | 0.975 (n=1) | 0.956 (n=1) |
| probe/cube_yaw_mean/linear | 0.653 ± 0.028 | 0.642 (n=1) | 0.640 (n=1) | 0.640 (n=1) | 0.736 (n=1) | -0.137 ± 0.022 | 0.099 (n=1) | 0.103 (n=1) | -0.167 (n=1) |
| probe/cube_yaw_mean/trees | 0.692 ± 0.019 | 0.697 (n=1) | 0.690 (n=1) | 0.686 (n=1) | 0.736 (n=1) | -0.117 ± 0.058 | 0.105 (n=1) | 0.052 (n=1) | -0.187 (n=1) |
| drift/k1/model | 0.012 ± 0.001 | 0.012 (n=1) | 0.012 (n=1) | 0.015 (n=1) | 0.013 (n=1) | 0.004 ± 0.000 | 0.005 (n=1) | 0.005 (n=1) | 0.004 (n=1) |
| drift/k5/model | 0.023 ± 0.001 | 0.023 (n=1) | 0.023 (n=1) | 0.048 (n=1) | 0.029 (n=1) | 0.018 ± 0.002 | 0.040 (n=1) | 0.041 (n=1) | 0.030 (n=1) |
| drift/k10/model | 0.035 ± 0.002 | 0.035 (n=1) | 0.035 (n=1) | 0.107 (n=1) | 0.062 (n=1) | 0.028 ± 0.003 | 0.053 (n=1) | 0.056 (n=1) | 0.054 (n=1) |
| drift/k1/copy_last | 0.439 ± 0.039 | 0.439 (n=1) | 0.438 (n=1) | 0.420 (n=1) | 0.425 (n=1) | 0.547 ± 0.030 | 0.359 (n=1) | 0.344 (n=1) | 0.349 (n=1) |
| drift/k5/copy_last | 1.528 ± 0.020 | 1.524 (n=1) | 1.523 (n=1) | 1.531 (n=1) | 1.568 (n=1) | 1.622 ± 0.010 | 1.494 (n=1) | 1.508 (n=1) | 1.406 (n=1) |
| drift/k10/copy_last | 1.383 ± 0.020 | 1.383 (n=1) | 1.383 (n=1) | 1.452 (n=1) | 1.412 (n=1) | 1.393 ± 0.015 | 1.339 (n=1) | 1.383 (n=1) | 1.345 (n=1) |
| pdrift/k1/pos_cm/model | 2.091 ± 0.370 | 2.097 (n=1) | 2.254 (n=1) | 2.356 (n=1) | 1.677 (n=1) | 2.347 ± 0.340 | 1.984 (n=1) | 1.880 (n=1) | 1.763 (n=1) |
| pdrift/k5/pos_cm/model | 2.364 ± 0.556 | 2.504 (n=1) | 2.633 (n=1) | 2.789 (n=1) | 2.110 (n=1) | 2.441 ± 0.261 | 2.129 (n=1) | 2.012 (n=1) | 1.902 (n=1) |
| pdrift/k10/pos_cm/model | 2.519 ± 0.496 | 2.615 (n=1) | 2.712 (n=1) | 3.317 (n=1) | 2.735 (n=1) | 2.460 ± 0.357 | 2.168 (n=1) | 2.088 (n=1) | 1.968 (n=1) |
| pdrift/k10/pos_cm/copy_last | 16.334 ± 0.048 | 16.317 (n=1) | 16.324 (n=1) | 16.346 (n=1) | 16.278 (n=1) | 16.550 ± 0.133 | 16.537 (n=1) | 16.506 (n=1) | 15.693 (n=1) |
| pdrift/k10/pos_cm/reader | 1.064 ± 0.146 | 1.116 (n=1) | 1.117 (n=1) | 1.107 (n=1) | 1.102 (n=1) | 2.430 ± 0.286 | 2.043 (n=1) | 1.945 (n=1) | 1.455 (n=1) |
| pdrift/k1/pos_self_cm/model | 1.981 ± 0.419 | 1.993 (n=1) | 2.163 (n=1) | 2.260 (n=1) | 1.577 (n=1) | 1.276 ± 0.285 | 1.449 (n=1) | 1.427 (n=1) | 1.090 (n=1) |
| pdrift/k5/pos_self_cm/model | 2.295 ± 0.529 | 2.458 (n=1) | 2.607 (n=1) | 2.777 (n=1) | 2.080 (n=1) | 1.394 ± 0.307 | 1.667 (n=1) | 1.548 (n=1) | 1.404 (n=1) |
| pdrift/k10/pos_self_cm/model | 2.433 ± 0.524 | 2.541 (n=1) | 2.623 (n=1) | 3.323 (n=1) | 2.729 (n=1) | 1.465 ± 0.329 | 1.705 (n=1) | 1.713 (n=1) | 1.493 (n=1) |
| pdrift/k10/pos_self_cm/copy_last | 16.353 ± 0.091 | 16.337 (n=1) | 16.342 (n=1) | 16.400 (n=1) | 16.305 (n=1) | 16.643 ± 0.204 | 16.564 (n=1) | 16.501 (n=1) | 15.695 (n=1) |
| pdrift/k10/yaw_self_deg/model | 8.841 ± 4.177 | 9.199 (n=1) | 9.232 (n=1) | 9.481 (n=1) | 6.322 (n=1) | 6.446 ± 0.681 | 11.378 (n=1) | 10.899 (n=1) | 7.313 (n=1) |
| pdrift/k10/yaw_self_deg/copy_last | 12.327 ± 0.268 | 12.756 (n=1) | 12.803 (n=1) | 12.560 (n=1) | 11.644 (n=1) | 16.062 ± 0.512 | 15.111 (n=1) | 15.620 (n=1) | 16.156 (n=1) |
| health/effective_rank | 76.297 ± 0.591 | 76.491 (n=1) | 76.438 (n=1) | 76.620 (n=1) | 60.518 (n=1) | 92.760 ± 0.627 | 73.529 (n=1) | 62.022 (n=1) | 124 (n=1) |
| health/dead_slots | 0.000 ± 0.000 | 0.000 (n=1) | 0.000 (n=1) | 0.000 (n=1) | 0.000 (n=1) | 0.000 ± 0.000 | 0.000 (n=1) | 0.000 (n=1) | 0.000 (n=1) |
| health/redundancy/slots_r2_gt_0.9 | 192 ± 0.000 | 192 (n=1) | 192 (n=1) | 192 (n=1) | 192 (n=1) | 192 ± 0.000 | 192 (n=1) | 192 (n=1) | 192 (n=1) |
| health/redundancy/slots_r2_gt_0.99 | 192 ± 0.000 | 191 (n=1) | 191 (n=1) | 192 (n=1) | 192 (n=1) | 192 ± 0.000 | 192 (n=1) | 192 (n=1) | 192 (n=1) |
| health/redundancy/pairs_corr_gt_0.9 | 0.000 ± 0.000 | 0.000 (n=1) | 0.000 (n=1) | 0.000 (n=1) | 0.000 (n=1) | 0.000 ± 0.000 | 0.000 (n=1) | 0.000 (n=1) | 0.000 (n=1) |
| health/redundancy/pcs_90 | 43.000 ± 0.000 | 43.000 (n=1) | 43.000 (n=1) | 43.000 (n=1) | 34.000 (n=1) | 59.667 ± 1.434 | 44.000 (n=1) | 36.000 (n=1) | 89.000 (n=1) |
| health/redundancy/pcs_99 | 54.000 ± 0.000 | 54.000 (n=1) | 54.000 (n=1) | 54.000 (n=1) | 41.000 (n=1) | 72.667 ± 1.434 | 54.000 (n=1) | 43.000 (n=1) | 109 (n=1) |
| health/redundancy/loo_pos_droppable | 192 ± 0.000 | 192 (n=1) | 192 (n=1) | 192 (n=1) | 192 (n=1) | 192 ± 0.000 | 192 (n=1) | 192 (n=1) | 192 (n=1) |
| health/redundancy/loo_yaw_droppable | 190 ± 4.968 | 187 (n=1) | 185 (n=1) | 185 (n=1) | 192 (n=1) | 104 ± 7.985 | 87.000 (n=1) | 59.000 (n=1) | 101 (n=1) |
| health/redundancy/loo_both_droppable | 190 ± 4.968 | 187 (n=1) | 185 (n=1) | 185 (n=1) | 192 (n=1) | 104 ± 7.985 | 87.000 (n=1) | 59.000 (n=1) | 101 (n=1) |
| drift/k2/copy_last | 1.008 ± 0.059 | 1.005 (n=1) | 1.004 (n=1) | 0.975 (n=1) | 1.003 (n=1) | 1.091 ± 0.031 | 0.863 (n=1) | 0.872 (n=1) | 0.758 (n=1) |
| drift/k2/model | 0.015 ± 0.001 | 0.015 (n=1) | 0.015 (n=1) | 0.020 (n=1) | 0.016 (n=1) | 0.007 ± 0.001 | 0.010 (n=1) | 0.010 (n=1) | 0.009 (n=1) |
| drift/k3/copy_last | 1.290 ± 0.034 | 1.287 (n=1) | 1.286 (n=1) | 1.268 (n=1) | 1.325 (n=1) | 1.386 ± 0.020 | 1.209 (n=1) | 1.228 (n=1) | 1.076 (n=1) |
| drift/k3/model | 0.017 ± 0.001 | 0.017 (n=1) | 0.017 (n=1) | 0.027 (n=1) | 0.019 (n=1) | 0.010 ± 0.001 | 0.017 (n=1) | 0.017 (n=1) | 0.015 (n=1) |
| drift/k4/copy_last | 1.430 ± 0.019 | 1.427 (n=1) | 1.427 (n=1) | 1.423 (n=1) | 1.487 (n=1) | 1.521 ± 0.005 | 1.392 (n=1) | 1.409 (n=1) | 1.286 (n=1) |
| drift/k4/model | 0.020 ± 0.001 | 0.020 (n=1) | 0.020 (n=1) | 0.036 (n=1) | 0.024 (n=1) | 0.013 ± 0.001 | 0.027 (n=1) | 0.028 (n=1) | 0.022 (n=1) |
| drift/k6/copy_last | 1.545 ± 0.028 | 1.546 (n=1) | 1.544 (n=1) | 1.556 (n=1) | 1.552 (n=1) | 1.633 ± 0.017 | 1.498 (n=1) | 1.520 (n=1) | 1.429 (n=1) |
| drift/k6/model | 0.026 ± 0.001 | 0.026 (n=1) | 0.026 (n=1) | 0.064 (n=1) | 0.035 (n=1) | 0.022 ± 0.003 | 0.050 (n=1) | 0.053 (n=1) | 0.038 (n=1) |
| drift/k7/copy_last | 1.453 ± 0.026 | 1.457 (n=1) | 1.456 (n=1) | 1.487 (n=1) | 1.468 (n=1) | 1.520 ± 0.008 | 1.409 (n=1) | 1.438 (n=1) | 1.385 (n=1) |
| drift/k7/model | 0.029 ± 0.001 | 0.029 (n=1) | 0.029 (n=1) | 0.080 (n=1) | 0.041 (n=1) | 0.025 ± 0.003 | 0.057 (n=1) | 0.062 (n=1) | 0.045 (n=1) |
| drift/k8/copy_last | 1.298 ± 0.007 | 1.299 (n=1) | 1.299 (n=1) | 1.368 (n=1) | 1.354 (n=1) | 1.320 ± 0.015 | 1.288 (n=1) | 1.337 (n=1) | 1.322 (n=1) |
| drift/k8/model | 0.032 ± 0.000 | 0.031 (n=1) | 0.031 (n=1) | 0.092 (n=1) | 0.048 (n=1) | 0.027 ± 0.003 | 0.060 (n=1) | 0.065 (n=1) | 0.051 (n=1) |
| drift/k9/copy_last | 1.249 ± 0.012 | 1.248 (n=1) | 1.249 (n=1) | 1.341 (n=1) | 1.320 (n=1) | 1.243 ± 0.027 | 1.253 (n=1) | 1.307 (n=1) | 1.307 (n=1) |
| drift/k9/model | 0.033 ± 0.001 | 0.033 (n=1) | 0.033 (n=1) | 0.100 (n=1) | 0.055 (n=1) | 0.027 ± 0.003 | 0.056 (n=1) | 0.060 (n=1) | 0.053 (n=1) |
| drift/note_spread | 190 ± 0.609 | 190 (n=1) | 190 (n=1) | 188 (n=1) | 190 (n=1) | 191 ± 0.658 | 190 (n=1) | 191 (n=1) | 193 (n=1) |
| health/median_slot_std | 0.994 ± 0.017 | 0.979 (n=1) | 0.978 (n=1) | 1.012 (n=1) | 0.992 (n=1) | 0.990 ± 0.007 | 0.988 (n=1) | 0.993 (n=1) | 1.007 (n=1) |
| health/redundancy/constant_slots | 0.000 ± 0.000 | 0.000 (n=1) | 0.000 (n=1) | 0.000 (n=1) | 0.000 (n=1) | 0.000 ± 0.000 | 0.000 (n=1) | 0.000 (n=1) | 0.000 (n=1) |
| health/redundancy/loo_pos_max_drop | 0.000 ± 0.000 | 0.000 (n=1) | 0.000 (n=1) | 0.000 (n=1) | 0.000 (n=1) | 0.001 ± 0.000 | 0.001 (n=1) | 0.001 (n=1) | 0.001 (n=1) |
| health/redundancy/loo_yaw_max_drop | 0.009 ± 0.009 | 0.010 (n=1) | 0.011 (n=1) | 0.009 (n=1) | 0.003 (n=1) | 0.008 ± 0.004 | 0.006 (n=1) | 0.008 (n=1) | 0.022 (n=1) |
| health/redundancy/median_slot_r2 | 0.997 ± 0.000 | 0.997 (n=1) | 0.997 (n=1) | 0.997 (n=1) | 0.998 (n=1) | 0.997 ± 0.000 | 0.998 (n=1) | 0.999 (n=1) | 0.996 (n=1) |
| health/redundancy/reader_pos_r2 | 0.996 ± 0.001 | 0.995 (n=1) | 0.995 (n=1) | 0.996 (n=1) | 0.996 (n=1) | 0.973 ± 0.008 | 0.983 (n=1) | 0.985 (n=1) | 0.990 (n=1) |
| health/redundancy/reader_yaw_r2 | 0.644 ± 0.022 | 0.634 (n=1) | 0.630 (n=1) | 0.632 (n=1) | 0.735 (n=1) | -0.129 ± 0.025 | 0.113 (n=1) | 0.097 (n=1) | -0.170 (n=1) |
| pdrift/k1/pos_cm/copy_last | 4.434 ± 0.081 | 4.411 (n=1) | 4.419 (n=1) | 4.504 (n=1) | 4.439 (n=1) | 5.125 ± 0.262 | 4.884 (n=1) | 4.926 (n=1) | 4.946 (n=1) |
| pdrift/k1/pos_cm/reader | 1.035 ± 0.127 | 1.016 (n=1) | 1.018 (n=1) | 1.012 (n=1) | 1.051 (n=1) | 2.390 ± 0.381 | 1.918 (n=1) | 1.899 (n=1) | 1.476 (n=1) |
| pdrift/k1/pos_self_cm/copy_last | 4.514 ± 0.088 | 4.482 (n=1) | 4.489 (n=1) | 4.525 (n=1) | 4.473 (n=1) | 5.163 ± 0.207 | 4.813 (n=1) | 4.761 (n=1) | 4.749 (n=1) |
| pdrift/k1/yaw_self_deg/copy_last | 5.436 ± 0.317 | 5.765 (n=1) | 5.720 (n=1) | 5.545 (n=1) | 4.940 (n=1) | 10.330 ± 0.657 | 8.700 (n=1) | 8.605 (n=1) | 7.885 (n=1) |
| pdrift/k1/yaw_self_deg/model | 6.578 ± 3.196 | 6.609 (n=1) | 6.415 (n=1) | 6.413 (n=1) | 3.770 (n=1) | 5.147 ± 0.750 | 6.792 (n=1) | 7.384 (n=1) | 5.220 (n=1) |
| pdrift/k2/pos_cm/copy_last | 8.066 ± 0.075 | 8.046 (n=1) | 8.050 (n=1) | 8.117 (n=1) | 8.069 (n=1) | 8.625 ± 0.261 | 8.436 (n=1) | 8.464 (n=1) | 8.618 (n=1) |
| pdrift/k2/pos_cm/model | 2.228 ± 0.365 | 2.309 (n=1) | 2.485 (n=1) | 2.465 (n=1) | 1.812 (n=1) | 2.334 ± 0.372 | 2.029 (n=1) | 1.927 (n=1) | 1.750 (n=1) |
| pdrift/k2/pos_cm/reader | 1.032 ± 0.093 | 1.000 (n=1) | 1.008 (n=1) | 1.021 (n=1) | 1.045 (n=1) | 2.370 ± 0.444 | 1.980 (n=1) | 1.966 (n=1) | 1.446 (n=1) |
| pdrift/k2/pos_self_cm/copy_last | 8.244 ± 0.063 | 8.176 (n=1) | 8.193 (n=1) | 8.274 (n=1) | 8.185 (n=1) | 9.068 ± 0.366 | 8.788 (n=1) | 8.657 (n=1) | 8.671 (n=1) |
| pdrift/k2/pos_self_cm/model | 2.136 ± 0.465 | 2.232 (n=1) | 2.410 (n=1) | 2.464 (n=1) | 1.727 (n=1) | 1.337 ± 0.270 | 1.458 (n=1) | 1.457 (n=1) | 1.216 (n=1) |
| pdrift/k2/yaw_self_deg/copy_last | 8.434 ± 0.144 | 8.783 (n=1) | 8.819 (n=1) | 8.305 (n=1) | 7.762 (n=1) | 13.613 ± 0.866 | 11.877 (n=1) | 12.273 (n=1) | 12.019 (n=1) |
| pdrift/k2/yaw_self_deg/model | 6.890 ± 3.350 | 7.297 (n=1) | 7.450 (n=1) | 7.340 (n=1) | 4.195 (n=1) | 5.323 ± 0.567 | 7.252 (n=1) | 7.818 (n=1) | 5.398 (n=1) |
| pdrift/k3/pos_cm/copy_last | 11.200 ± 0.075 | 11.183 (n=1) | 11.183 (n=1) | 11.251 (n=1) | 11.204 (n=1) | 11.691 ± 0.229 | 11.551 (n=1) | 11.548 (n=1) | 11.520 (n=1) |
| pdrift/k3/pos_cm/model | 2.235 ± 0.369 | 2.339 (n=1) | 2.509 (n=1) | 2.542 (n=1) | 1.872 (n=1) | 2.348 ± 0.357 | 2.072 (n=1) | 1.938 (n=1) | 1.804 (n=1) |
| pdrift/k3/pos_cm/reader | 1.032 ± 0.123 | 1.019 (n=1) | 1.023 (n=1) | 1.009 (n=1) | 1.064 (n=1) | 2.366 ± 0.401 | 1.982 (n=1) | 1.969 (n=1) | 1.457 (n=1) |
| pdrift/k3/pos_self_cm/copy_last | 11.365 ± 0.122 | 11.339 (n=1) | 11.347 (n=1) | 11.417 (n=1) | 11.317 (n=1) | 12.154 ± 0.345 | 11.899 (n=1) | 11.895 (n=1) | 11.531 (n=1) |
| pdrift/k3/pos_self_cm/model | 2.172 ± 0.456 | 2.293 (n=1) | 2.469 (n=1) | 2.525 (n=1) | 1.777 (n=1) | 1.364 ± 0.326 | 1.517 (n=1) | 1.509 (n=1) | 1.281 (n=1) |
| pdrift/k3/yaw_self_deg/copy_last | 9.416 ± 0.211 | 9.646 (n=1) | 9.711 (n=1) | 9.325 (n=1) | 8.684 (n=1) | 15.743 ± 1.055 | 13.380 (n=1) | 13.767 (n=1) | 13.456 (n=1) |
| pdrift/k3/yaw_self_deg/model | 6.950 ± 3.576 | 7.001 (n=1) | 7.016 (n=1) | 6.842 (n=1) | 4.498 (n=1) | 5.482 ± 0.448 | 7.686 (n=1) | 8.604 (n=1) | 5.403 (n=1) |
| pdrift/k4/pos_cm/copy_last | 13.812 ± 0.083 | 13.803 (n=1) | 13.800 (n=1) | 13.863 (n=1) | 13.827 (n=1) | 14.257 ± 0.155 | 14.159 (n=1) | 14.138 (n=1) | 13.735 (n=1) |
| pdrift/k4/pos_cm/model | 2.281 ± 0.314 | 2.319 (n=1) | 2.476 (n=1) | 2.566 (n=1) | 1.963 (n=1) | 2.384 ± 0.387 | 2.105 (n=1) | 1.954 (n=1) | 1.806 (n=1) |
| pdrift/k4/pos_cm/reader | 1.014 ± 0.094 | 1.013 (n=1) | 1.018 (n=1) | 1.004 (n=1) | 1.049 (n=1) | 2.382 ± 0.305 | 1.978 (n=1) | 1.929 (n=1) | 1.390 (n=1) |
| pdrift/k4/pos_self_cm/copy_last | 13.949 ± 0.140 | 13.904 (n=1) | 13.913 (n=1) | 13.968 (n=1) | 13.932 (n=1) | 14.624 ± 0.203 | 14.379 (n=1) | 14.404 (n=1) | 13.755 (n=1) |
| pdrift/k4/pos_self_cm/model | 2.222 ± 0.332 | 2.265 (n=1) | 2.444 (n=1) | 2.546 (n=1) | 1.897 (n=1) | 1.358 ± 0.302 | 1.519 (n=1) | 1.568 (n=1) | 1.344 (n=1) |
| pdrift/k4/yaw_self_deg/copy_last | 9.535 ± 0.254 | 9.623 (n=1) | 9.714 (n=1) | 9.401 (n=1) | 8.665 (n=1) | 16.394 ± 0.678 | 14.194 (n=1) | 14.635 (n=1) | 14.858 (n=1) |
| pdrift/k4/yaw_self_deg/model | 7.174 ± 3.951 | 7.498 (n=1) | 7.452 (n=1) | 7.187 (n=1) | 4.566 (n=1) | 5.814 ± 0.239 | 8.481 (n=1) | 9.371 (n=1) | 5.781 (n=1) |
| pdrift/k5/pos_cm/copy_last | 15.725 ± 0.074 | 15.713 (n=1) | 15.711 (n=1) | 15.776 (n=1) | 15.737 (n=1) | 16.135 ± 0.118 | 16.048 (n=1) | 16.019 (n=1) | 15.330 (n=1) |
| pdrift/k5/pos_cm/reader | 1.041 ± 0.100 | 1.032 (n=1) | 1.027 (n=1) | 1.014 (n=1) | 1.089 (n=1) | 2.425 ± 0.272 | 1.989 (n=1) | 1.922 (n=1) | 1.460 (n=1) |
| pdrift/k5/pos_self_cm/copy_last | 15.855 ± 0.124 | 15.833 (n=1) | 15.838 (n=1) | 15.845 (n=1) | 15.837 (n=1) | 16.420 ± 0.151 | 16.211 (n=1) | 16.207 (n=1) | 15.309 (n=1) |
| pdrift/k5/yaw_self_deg/copy_last | 9.899 ± 0.245 | 10.235 (n=1) | 10.071 (n=1) | 9.878 (n=1) | 8.993 (n=1) | 17.122 ± 0.840 | 15.243 (n=1) | 15.651 (n=1) | 16.076 (n=1) |
| pdrift/k5/yaw_self_deg/model | 7.676 ± 4.006 | 7.941 (n=1) | 7.770 (n=1) | 7.435 (n=1) | 5.118 (n=1) | 5.896 ± 0.067 | 9.980 (n=1) | 10.019 (n=1) | 6.455 (n=1) |
| pdrift/k6/pos_cm/copy_last | 16.796 ± 0.046 | 16.780 (n=1) | 16.780 (n=1) | 16.841 (n=1) | 16.796 (n=1) | 17.139 ± 0.104 | 17.086 (n=1) | 17.040 (n=1) | 16.159 (n=1) |
| pdrift/k6/pos_cm/model | 2.435 ± 0.390 | 2.513 (n=1) | 2.637 (n=1) | 2.851 (n=1) | 2.278 (n=1) | 2.568 ± 0.260 | 2.151 (n=1) | 2.129 (n=1) | 1.978 (n=1) |
| pdrift/k6/pos_cm/reader | 1.083 ± 0.132 | 1.078 (n=1) | 1.092 (n=1) | 1.056 (n=1) | 1.126 (n=1) | 2.577 ± 0.308 | 2.063 (n=1) | 2.056 (n=1) | 1.496 (n=1) |
| pdrift/k6/pos_self_cm/copy_last | 16.883 ± 0.109 | 16.885 (n=1) | 16.891 (n=1) | 16.867 (n=1) | 16.847 (n=1) | 17.327 ± 0.183 | 17.203 (n=1) | 17.152 (n=1) | 16.113 (n=1) |
| pdrift/k6/pos_self_cm/model | 2.365 ± 0.366 | 2.442 (n=1) | 2.578 (n=1) | 2.796 (n=1) | 2.207 (n=1) | 1.456 ± 0.304 | 1.622 (n=1) | 1.573 (n=1) | 1.451 (n=1) |
| pdrift/k6/yaw_self_deg/copy_last | 11.628 ± 0.950 | 12.179 (n=1) | 12.116 (n=1) | 11.229 (n=1) | 10.723 (n=1) | 17.193 ± 0.783 | 16.174 (n=1) | 16.593 (n=1) | 16.551 (n=1) |
| pdrift/k6/yaw_self_deg/model | 7.935 ± 3.727 | 8.408 (n=1) | 8.405 (n=1) | 8.059 (n=1) | 5.390 (n=1) | 6.460 ± 0.555 | 10.637 (n=1) | 10.715 (n=1) | 6.740 (n=1) |
| pdrift/k7/pos_cm/copy_last | 16.983 ± 0.037 | 16.965 (n=1) | 16.966 (n=1) | 17.024 (n=1) | 16.959 (n=1) | 17.246 ± 0.072 | 17.241 (n=1) | 17.195 (n=1) | 16.368 (n=1) |
| pdrift/k7/pos_cm/model | 2.556 ± 0.538 | 2.661 (n=1) | 2.764 (n=1) | 3.099 (n=1) | 2.512 (n=1) | 2.671 ± 0.339 | 2.161 (n=1) | 2.105 (n=1) | 2.018 (n=1) |
| pdrift/k7/pos_cm/reader | 1.091 ± 0.112 | 1.095 (n=1) | 1.098 (n=1) | 1.095 (n=1) | 1.188 (n=1) | 2.645 ± 0.347 | 2.001 (n=1) | 1.991 (n=1) | 1.505 (n=1) |
| pdrift/k7/pos_self_cm/copy_last | 17.021 ± 0.076 | 16.977 (n=1) | 16.998 (n=1) | 17.038 (n=1) | 16.980 (n=1) | 17.358 ± 0.148 | 17.285 (n=1) | 17.224 (n=1) | 16.292 (n=1) |
| pdrift/k7/pos_self_cm/model | 2.482 ± 0.526 | 2.578 (n=1) | 2.711 (n=1) | 3.069 (n=1) | 2.432 (n=1) | 1.502 ± 0.283 | 1.699 (n=1) | 1.643 (n=1) | 1.480 (n=1) |
| pdrift/k7/yaw_self_deg/copy_last | 12.727 ± 0.431 | 12.953 (n=1) | 12.855 (n=1) | 12.729 (n=1) | 11.929 (n=1) | 16.834 ± 1.709 | 16.048 (n=1) | 16.585 (n=1) | 16.490 (n=1) |
| pdrift/k7/yaw_self_deg/model | 8.248 ± 3.980 | 8.599 (n=1) | 8.848 (n=1) | 8.128 (n=1) | 5.671 (n=1) | 6.644 ± 0.750 | 10.610 (n=1) | 10.589 (n=1) | 7.147 (n=1) |
| pdrift/k8/pos_cm/copy_last | 16.629 ± 0.039 | 16.607 (n=1) | 16.607 (n=1) | 16.648 (n=1) | 16.586 (n=1) | 16.833 ± 0.045 | 16.860 (n=1) | 16.816 (n=1) | 16.136 (n=1) |
| pdrift/k8/pos_cm/model | 2.548 ± 0.409 | 2.641 (n=1) | 2.735 (n=1) | 3.282 (n=1) | 2.638 (n=1) | 2.632 ± 0.410 | 2.171 (n=1) | 2.071 (n=1) | 1.985 (n=1) |
| pdrift/k8/pos_cm/reader | 1.080 ± 0.104 | 1.097 (n=1) | 1.096 (n=1) | 1.111 (n=1) | 1.145 (n=1) | 2.606 ± 0.408 | 2.020 (n=1) | 1.960 (n=1) | 1.470 (n=1) |
| pdrift/k8/pos_self_cm/copy_last | 16.676 ± 0.021 | 16.637 (n=1) | 16.651 (n=1) | 16.669 (n=1) | 16.600 (n=1) | 16.799 ± 0.023 | 16.817 (n=1) | 16.795 (n=1) | 16.103 (n=1) |
| pdrift/k8/pos_self_cm/model | 2.467 ± 0.404 | 2.543 (n=1) | 2.650 (n=1) | 3.240 (n=1) | 2.546 (n=1) | 1.515 ± 0.302 | 1.708 (n=1) | 1.676 (n=1) | 1.500 (n=1) |
| pdrift/k8/yaw_self_deg/copy_last | 12.685 ± 0.309 | 12.834 (n=1) | 12.859 (n=1) | 12.655 (n=1) | 11.918 (n=1) | 15.704 ± 1.159 | 15.672 (n=1) | 15.833 (n=1) | 16.344 (n=1) |
| pdrift/k8/yaw_self_deg/model | 8.402 ± 3.701 | 8.802 (n=1) | 8.944 (n=1) | 8.543 (n=1) | 6.243 (n=1) | 6.563 ± 0.563 | 11.012 (n=1) | 10.669 (n=1) | 7.444 (n=1) |
| pdrift/k9/pos_cm/copy_last | 16.425 ± 0.050 | 16.413 (n=1) | 16.417 (n=1) | 16.437 (n=1) | 16.375 (n=1) | 16.607 ± 0.068 | 16.632 (n=1) | 16.598 (n=1) | 15.879 (n=1) |
| pdrift/k9/pos_cm/model | 2.570 ± 0.484 | 2.585 (n=1) | 2.731 (n=1) | 3.100 (n=1) | 2.708 (n=1) | 2.597 ± 0.359 | 2.233 (n=1) | 2.104 (n=1) | 1.993 (n=1) |
| pdrift/k9/pos_cm/reader | 1.056 ± 0.141 | 1.073 (n=1) | 1.079 (n=1) | 1.113 (n=1) | 1.103 (n=1) | 2.588 ± 0.405 | 2.084 (n=1) | 1.987 (n=1) | 1.463 (n=1) |
| pdrift/k9/pos_self_cm/copy_last | 16.458 ± 0.040 | 16.446 (n=1) | 16.452 (n=1) | 16.514 (n=1) | 16.374 (n=1) | 16.548 ± 0.073 | 16.549 (n=1) | 16.528 (n=1) | 15.836 (n=1) |
| pdrift/k9/pos_self_cm/model | 2.506 ± 0.470 | 2.502 (n=1) | 2.684 (n=1) | 3.095 (n=1) | 2.653 (n=1) | 1.496 ± 0.294 | 1.760 (n=1) | 1.687 (n=1) | 1.508 (n=1) |
| pdrift/k9/yaw_self_deg/copy_last | 12.278 ± 0.305 | 12.419 (n=1) | 12.504 (n=1) | 12.493 (n=1) | 11.979 (n=1) | 15.274 ± 0.598 | 15.418 (n=1) | 16.076 (n=1) | 15.673 (n=1) |
| pdrift/k9/yaw_self_deg/model | 8.472 ± 3.057 | 9.030 (n=1) | 8.893 (n=1) | 8.761 (n=1) | 6.334 (n=1) | 6.408 ± 0.491 | 10.934 (n=1) | 11.387 (n=1) | 7.535 (n=1) |
| plan/all/n | 200 ± 0.000 | 200 (n=1) | 200 (n=1) | 200 (n=1) | 200 (n=1) | 200 ± 0.000 | 200 (n=1) | 200 (n=1) | 200 (n=1) |
| plan/all/success_pose10 | 71.3 ± 8.1 | 68.5 (n=1) | 72.5 (n=1) | 71.0 (n=1) | 67.5 (n=1) | 57.5 ± 4.5 | 57.0 (n=1) | 63.0 (n=1) | 54.0 (n=1) |
| plan/all/success_pose30 | 76.7 ± 6.8 | 76.5 (n=1) | 76.5 (n=1) | 75.5 (n=1) | 72.0 (n=1) | 63.2 ± 8.3 | 67.0 (n=1) | 69.0 (n=1) | 58.5 (n=1) |
| plan/check/final_pos_matches_success | 1.000 ± 0.000 | 1.000 (n=1) | 1.000 (n=1) | 1.000 (n=1) | 1.000 (n=1) | 1.000 ± 0.000 | 1.000 (n=1) | 1.000 (n=1) | 1.000 (n=1) |
| plan/must_move/n | 125 ± 0.000 | 125 (n=1) | 125 (n=1) | 125 (n=1) | 125 (n=1) | 125 ± 0.000 | 125 (n=1) | 125 (n=1) | 125 (n=1) |
| plan/must_move/success_pose10 | 55.7 ± 12.9 | 51.2 (n=1) | 57.6 (n=1) | 55.2 (n=1) | 49.6 (n=1) | 33.6 ± 7.2 | 33.6 (n=1) | 42.4 (n=1) | 28.0 (n=1) |
| plan/must_move/success_pose30 | 62.7 ± 10.9 | 62.4 (n=1) | 62.4 (n=1) | 60.8 (n=1) | 55.2 (n=1) | 41.1 ± 13.2 | 47.2 (n=1) | 50.4 (n=1) | 33.6 (n=1) |
| plan/turn_needed/n | 48.000 ± 0.000 | 48.000 (n=1) | 48.000 (n=1) | 48.000 (n=1) | 48.000 (n=1) | 48.000 ± 0.000 | 48.000 (n=1) | 48.000 (n=1) | 48.000 (n=1) |
| probe/cube_pos_mean/knn | 0.974 ± 0.007 | 0.976 (n=1) | 0.976 (n=1) | 0.968 (n=1) | 0.976 (n=1) | 0.967 ± 0.003 | 0.981 (n=1) | 0.985 (n=1) | 0.926 (n=1) |
| probe/cube_pos_x/knn | 0.950 ± 0.006 | 0.951 (n=1) | 0.950 (n=1) | 0.939 (n=1) | 0.951 (n=1) | 0.968 ± 0.004 | 0.979 (n=1) | 0.980 (n=1) | 0.969 (n=1) |
| probe/cube_pos_x/linear | 0.996 ± 0.001 | 0.996 (n=1) | 0.996 (n=1) | 0.996 (n=1) | 0.996 (n=1) | 0.983 ± 0.006 | 0.990 (n=1) | 0.991 (n=1) | 0.991 (n=1) |
| probe/cube_pos_x/trees | 0.976 ± 0.004 | 0.976 (n=1) | 0.972 (n=1) | 0.974 (n=1) | 0.979 (n=1) | 0.966 ± 0.010 | 0.977 (n=1) | 0.975 (n=1) | 0.953 (n=1) |
| probe/cube_pos_y/knn | 0.987 ± 0.014 | 0.991 (n=1) | 0.991 (n=1) | 0.985 (n=1) | 0.986 (n=1) | 0.971 ± 0.002 | 0.981 (n=1) | 0.988 (n=1) | 0.989 (n=1) |
| probe/cube_pos_y/linear | 0.996 ± 0.001 | 0.997 (n=1) | 0.996 (n=1) | 0.996 (n=1) | 0.996 (n=1) | 0.966 ± 0.004 | 0.972 (n=1) | 0.978 (n=1) | 0.993 (n=1) |
| probe/cube_pos_y/trees | 0.976 ± 0.002 | 0.975 (n=1) | 0.977 (n=1) | 0.971 (n=1) | 0.984 (n=1) | 0.959 ± 0.008 | 0.965 (n=1) | 0.972 (n=1) | 0.953 (n=1) |
| probe/cube_pos_z/knn | 0.985 ± 0.010 | 0.987 (n=1) | 0.987 (n=1) | 0.981 (n=1) | 0.991 (n=1) | 0.962 ± 0.005 | 0.981 (n=1) | 0.986 (n=1) | 0.819 (n=1) |
| probe/cube_pos_z/linear | 0.995 ± 0.002 | 0.994 (n=1) | 0.994 (n=1) | 0.995 (n=1) | 0.995 (n=1) | 0.974 ± 0.016 | 0.992 (n=1) | 0.992 (n=1) | 0.989 (n=1) |
| probe/cube_pos_z/trees | 0.975 ± 0.007 | 0.974 (n=1) | 0.972 (n=1) | 0.974 (n=1) | 0.983 (n=1) | 0.966 ± 0.010 | 0.979 (n=1) | 0.978 (n=1) | 0.963 (n=1) |
| probe/cube_yaw_cos4x/knn | 0.543 ± 0.022 | 0.548 (n=1) | 0.552 (n=1) | 0.507 (n=1) | 0.634 (n=1) | -0.326 ± 0.064 | -0.042 (n=1) | -0.072 (n=1) | -0.224 (n=1) |
| probe/cube_yaw_cos4x/linear | 0.643 ± 0.033 | 0.632 (n=1) | 0.621 (n=1) | 0.631 (n=1) | 0.712 (n=1) | -0.171 ± 0.048 | 0.272 (n=1) | 0.229 (n=1) | 0.184 (n=1) |
| probe/cube_yaw_cos4x/trees | 0.678 ± 0.018 | 0.688 (n=1) | 0.683 (n=1) | 0.695 (n=1) | 0.721 (n=1) | -0.188 ± 0.150 | 0.194 (n=1) | 0.128 (n=1) | 0.050 (n=1) |
| probe/cube_yaw_mean/knn | 0.569 ± 0.015 | 0.580 (n=1) | 0.580 (n=1) | 0.521 (n=1) | 0.652 (n=1) | -0.225 ± 0.042 | -0.056 (n=1) | -0.079 (n=1) | -0.366 (n=1) |
| probe/cube_yaw_sin4x/knn | 0.596 ± 0.011 | 0.612 (n=1) | 0.608 (n=1) | 0.536 (n=1) | 0.670 (n=1) | -0.124 ± 0.022 | -0.071 (n=1) | -0.086 (n=1) | -0.509 (n=1) |
| probe/cube_yaw_sin4x/linear | 0.662 ± 0.060 | 0.653 (n=1) | 0.658 (n=1) | 0.648 (n=1) | 0.761 (n=1) | -0.104 ± 0.024 | -0.074 (n=1) | -0.023 (n=1) | -0.518 (n=1) |
| probe/cube_yaw_sin4x/trees | 0.705 ± 0.025 | 0.706 (n=1) | 0.697 (n=1) | 0.677 (n=1) | 0.750 (n=1) | -0.046 ± 0.035 | 0.015 (n=1) | -0.024 (n=1) | -0.423 (n=1) |
| probe/gripper_open/knn | 0.967 ± 0.008 | 0.965 (n=1) | 0.965 (n=1) | 0.959 (n=1) | 0.977 (n=1) | 0.788 ± 0.034 | 0.907 (n=1) | 0.933 (n=1) | 0.845 (n=1) |
| probe/gripper_open/linear | 0.986 ± 0.001 | 0.987 (n=1) | 0.986 (n=1) | 0.987 (n=1) | 0.989 (n=1) | 0.851 ± 0.045 | 0.924 (n=1) | 0.947 (n=1) | 0.922 (n=1) |
| probe/gripper_open/trees | 0.967 ± 0.004 | 0.968 (n=1) | 0.963 (n=1) | 0.964 (n=1) | 0.964 (n=1) | 0.836 ± 0.030 | 0.928 (n=1) | 0.946 (n=1) | 0.884 (n=1) |
| probe/gripper_yaw_cos2x/knn | 0.939 ± 0.006 | 0.943 (n=1) | 0.943 (n=1) | 0.916 (n=1) | 0.964 (n=1) | 0.190 ± 0.080 | 0.567 (n=1) | 0.520 (n=1) | 0.189 (n=1) |
| probe/gripper_yaw_cos2x/linear | 0.994 ± 0.001 | 0.995 (n=1) | 0.995 (n=1) | 0.993 (n=1) | 0.994 (n=1) | 0.739 ± 0.015 | 0.860 (n=1) | 0.854 (n=1) | 0.820 (n=1) |
| probe/gripper_yaw_cos2x/trees | 0.977 ± 0.007 | 0.976 (n=1) | 0.978 (n=1) | 0.975 (n=1) | 0.983 (n=1) | 0.653 ± 0.057 | 0.833 (n=1) | 0.794 (n=1) | 0.711 (n=1) |
| probe/gripper_yaw_sin2x/knn | 0.943 ± 0.002 | 0.945 (n=1) | 0.944 (n=1) | 0.922 (n=1) | 0.957 (n=1) | -0.125 ± 0.023 | -0.106 (n=1) | -0.114 (n=1) | -0.368 (n=1) |
| probe/gripper_yaw_sin2x/linear | 0.994 ± 0.000 | 0.994 (n=1) | 0.994 (n=1) | 0.993 (n=1) | 0.993 (n=1) | -0.087 ± 0.063 | 0.030 (n=1) | 0.200 (n=1) | -0.200 (n=1) |
| probe/gripper_yaw_sin2x/trees | 0.975 ± 0.011 | 0.975 (n=1) | 0.974 (n=1) | 0.971 (n=1) | 0.980 (n=1) | -0.098 ± 0.038 | -0.077 (n=1) | -0.106 (n=1) | -0.238 (n=1) |
| probe/rel_yaw_cos4x/knn | 0.371 ± 0.016 | 0.366 (n=1) | 0.367 (n=1) | 0.405 (n=1) | 0.374 (n=1) | 0.377 ± 0.027 | 0.334 (n=1) | 0.335 (n=1) | 0.161 (n=1) |
| probe/rel_yaw_cos4x/linear | 0.449 ± 0.007 | 0.446 (n=1) | 0.444 (n=1) | 0.445 (n=1) | 0.454 (n=1) | 0.418 ± 0.022 | 0.423 (n=1) | 0.431 (n=1) | 0.371 (n=1) |
| probe/rel_yaw_cos4x/trees | 0.311 ± 0.043 | 0.305 (n=1) | 0.319 (n=1) | 0.351 (n=1) | 0.338 (n=1) | 0.311 ± 0.024 | 0.250 (n=1) | 0.256 (n=1) | 0.248 (n=1) |
| probe/rel_yaw_sin4x/knn | -0.044 ± 0.045 | -0.064 (n=1) | -0.059 (n=1) | -0.048 (n=1) | -0.045 (n=1) | -0.088 ± 0.031 | -0.099 (n=1) | -0.100 (n=1) | -0.261 (n=1) |
| probe/rel_yaw_sin4x/linear | -0.013 ± 0.005 | -0.014 (n=1) | -0.011 (n=1) | -0.012 (n=1) | 0.002 (n=1) | 0.003 ± 0.004 | -0.019 (n=1) | 0.003 (n=1) | -0.039 (n=1) |
| probe/rel_yaw_sin4x/trees | -0.149 ± 0.110 | -0.188 (n=1) | -0.202 (n=1) | -0.096 (n=1) | -0.098 (n=1) | -0.110 ± 0.006 | -0.172 (n=1) | -0.172 (n=1) | -0.258 (n=1) |

## Arm notes

- **cube-sigreg-idm-evoveto**: evo with the SUR-usefulness veto, 1 seed
- **cube-sigreg-idm-rs**: IDM + real-surprise weighting (I02, rotation only), 1 seed
- **cube-sigreg-idm-sur**: SUR old rule (its weight went to 0 by ~step 4k, so effectively off), 1 seed
- **cube-sigreg-none-sur**: SUR old rule (its weight went to 0 by ~step 4k, so effectively off), 1 seed
- **cube-sigreg-none-surleaky**: SUR (fixed weight update): the real SUR arm

## Planning per run (95% Wilson CI over episodes)

Success = cube within 4 cm of the goal (LeWM/OGBench's rule; it ignores the cube's rotation). pose<d> = that AND the cube's final yaw within d degrees of the goal's (folded to the cube's 90-degree symmetry, so errors run 0-45 and a random yaw averages 22.5). Yaw error on turn_needed: median at the end vs at the start (= what doing nothing leaves); halved = share of turn_needed episodes whose yaw error ended below half its starting value.

| run | all (n) | must_move (n) | turn_needed (n) | turn pose10 | turn pose15 | turn pose30 | turn yaw err end / start (median °) | turn halved |
|---|---|---|---|---|---|---|---|---|
| cube-sigreg-idm-evo-s0 | 76 [70–82] (200) | 62 [54–70] (125) | 56 [42–69] (48) | 52 [38–66] | 56 [42–69] | 56 [42–69] | 5.8 / 13.6 | 54 [40–67] |
| cube-sigreg-idm-evoveto-s0 | 78 [71–83] (200) | 64 [55–72] (125) | 58 [44–71] (48) | 56 [42–69] | 56 [42–69] | 58 [44–71] | 4.3 / 13.6 | 62 [48–75] |
| cube-sigreg-idm-rs-s0 | 76 [70–81] (200) | 62 [53–70] (125) | 52 [38–66] (48) | 46 [33–60] | 48 [34–62] | 52 [38–66] | 6.9 / 13.6 | 54 [40–67] |
| cube-sigreg-idm-s0 | 76 [69–81] (200) | 61 [52–69] (125) | 54 [40–67] (48) | 48 [34–62] | 48 [34–62] | 52 [38–66] | 6.6 / 13.6 | 52 [38–66] |
| cube-sigreg-idm-s1 | 80 [74–85] (200) | 69 [60–76] (125) | 67 [53–78] (48) | 58 [44–71] | 60 [46–73] | 60 [46–73] | 5.0 / 13.6 | 60 [46–73] |
| cube-sigreg-idm-s2 | 80 [73–85] (200) | 67 [59–75] (125) | 62 [48–75] (48) | 50 [36–64] | 52 [38–66] | 62 [48–75] | 6.8 / 13.6 | 54 [40–67] |
| cube-sigreg-idm-sur-s0 | 73 [66–79] (200) | 57 [48–65] (125) | 52 [38–66] (48) | 52 [38–66] | 52 [38–66] | 52 [38–66] | 4.8 / 13.6 | 58 [44–71] |
| cube-sigreg-none-s0 | 66 [59–72] (200) | 46 [37–54] (125) | 27 [17–41] (48) | 15 [7–27] | 17 [9–30] | 23 [13–37] | 15.0 / 13.6 | 25 [15–39] |
| cube-sigreg-none-s1 | 67 [60–73] (200) | 47 [39–56] (125) | 27 [17–41] (48) | 12 [6–25] | 19 [10–32] | 27 [17–41] | 15.2 / 13.6 | 17 [9–30] |
| cube-sigreg-none-s2 | 61 [54–67] (200) | 38 [30–46] (125) | 21 [12–34] (48) | 17 [9–30] | 19 [10–32] | 19 [10–32] | 12.2 / 13.6 | 27 [17–41] |
| cube-sigreg-none-sur-s1 | 68 [61–74] (200) | 48 [39–57] (125) | 29 [18–43] (48) | 12 [6–25] | 21 [12–34] | 27 [17–41] | 15.4 / 13.6 | 23 [13–37] |
| cube-sigreg-none-surleaky-s0 | 71 [64–77] (200) | 54 [45–62] (125) | 31 [20–45] (48) | 19 [10–32] | 21 [12–34] | 29 [18–43] | 14.8 / 13.6 | 31 [20–45] |
| published-lewm-cube | 60 [53–67] (200) | 36 [28–45] (125) | 21 [12–34] (48) | 15 [7–27] | 17 [9–30] | 19 [10–32] | 17.0 / 13.6 | 29 [18–43] |

## Drift rule (CLAUDE.md)

- cube-sigreg-idm-evo vs cube-sigreg-idm: rotation probe -0.004, drift k=10 -0.000: ok by the drift rule; imagination drift in cube position k=10 +0.11 cm: ok by the drift rule
- cube-sigreg-idm-evo vs cube-sigreg-none: rotation probe +0.485, drift k=10 +0.007: **not a win** (probes up, drift worse); imagination drift in cube position k=10 +1.08 cm: **not a win** (probes up, drift worse)
- cube-sigreg-idm-evoveto vs cube-sigreg-idm: rotation probe -0.005, drift k=10 -0.000: ok by the drift rule; imagination drift in cube position k=10 +0.19 cm: ok by the drift rule
- cube-sigreg-idm-evoveto vs cube-sigreg-none: rotation probe +0.484, drift k=10 +0.007: **not a win** (probes up, drift worse); imagination drift in cube position k=10 +1.16 cm: **not a win** (probes up, drift worse)
- cube-sigreg-idm-rs vs cube-sigreg-idm: rotation probe -0.005, drift k=10 +0.072: ok by the drift rule; imagination drift in cube position k=10 +0.89 cm: ok by the drift rule
- cube-sigreg-idm-rs vs cube-sigreg-none: rotation probe +0.484, drift k=10 +0.080: **not a win** (probes up, drift worse); imagination drift in cube position k=10 +1.86 cm: **not a win** (probes up, drift worse)
- cube-sigreg-idm-sur vs cube-sigreg-idm: rotation probe +0.031, drift k=10 +0.027: **not a win** (probes up, drift worse); imagination drift in cube position k=10 +0.30 cm: **not a win** (probes up, drift worse)
- cube-sigreg-idm-sur vs cube-sigreg-none: rotation probe +0.520, drift k=10 +0.034: **not a win** (probes up, drift worse); imagination drift in cube position k=10 +1.26 cm: **not a win** (probes up, drift worse)
- cube-sigreg-none-sur vs cube-sigreg-idm: rotation probe -0.373, drift k=10 +0.017: ok by the drift rule; imagination drift in cube position k=10 -0.73 cm: ok by the drift rule
- cube-sigreg-none-sur vs cube-sigreg-none: rotation probe +0.116, drift k=10 +0.025: **not a win** (probes up, drift worse); imagination drift in cube position k=10 +0.24 cm: **not a win** (probes up, drift worse)
- cube-sigreg-none-surleaky vs cube-sigreg-idm: rotation probe -0.339, drift k=10 +0.020: ok by the drift rule; imagination drift in cube position k=10 -0.72 cm: ok by the drift rule
- cube-sigreg-none-surleaky vs cube-sigreg-none: rotation probe +0.149, drift k=10 +0.028: **not a win** (probes up, drift worse); imagination drift in cube position k=10 +0.25 cm: **not a win** (probes up, drift worse)
- published quentinll/lewm-cube vs cube-sigreg-idm: rotation probe -0.519, drift k=10 +0.019: ok by the drift rule; imagination drift in cube position k=10 -0.94 cm: ok by the drift rule
- published quentinll/lewm-cube vs cube-sigreg-none: rotation probe -0.030, drift k=10 +0.027: ok by the drift rule; imagination drift in cube position k=10 +0.03 cm: ok by the drift rule
