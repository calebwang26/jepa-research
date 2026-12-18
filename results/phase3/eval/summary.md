# Evaluation summary

Mean ± 95% CI over seeds (t-distribution). Planning success in %. Drift: error of the imagined note k steps ahead, divided by the spread of real notes (0 = perfect, 1 = no better than the average note); copy_last = always guessing the last real note. pdrift = the same drift in physical units, so arms with differently shaped notes share one ruler: a linear reader (fitted per run on the probe episodes) turns notes into cube position and yaw, scored on clips from other held-out episodes. pos_cm = read(imagined) vs the true cube position; pos_cm/reader = read(real note) vs truth, the reader's own floor; pos_self_cm and yaw_self_deg = read(imagined) vs read(real note), the imagination alone (yaw is secondary: it is read far less well than position). In short: pos_self_cm = how much the imagination drifts (used for the drift rule); pos_cm = how wrong the imagined cube position ends up (what a planner experiences); pos_cm/reader = how well position can be read from the notes at all.

| metric | cube-sigreg-idm-sur (seeds 0) | cube-sigreg-none (seeds 0) | cube-sigreg-none-sur (seeds 1) | published quentinll/lewm-cube |
|---|---|---|---|---|
| plan/all/success | 73.0 (n=1) | 66.0 (n=1) | 67.5 (n=1) | 60.0 (n=1) |
| plan/must_move/success | 56.8 (n=1) | 45.6 (n=1) | 48.0 (n=1) | 36.0 (n=1) |
| plan/turn_needed/success | 52.1 (n=1) | 27.1 (n=1) | 29.2 (n=1) | 20.8 (n=1) |
| probe/rotation_mean/linear | 0.653 (n=1) | 0.126 (n=1) | 0.249 (n=1) | 0.103 (n=1) |
| probe/rotation_mean/knn | 0.592 (n=1) | -0.011 (n=1) | 0.097 (n=1) | -0.169 (n=1) |
| probe/rotation_mean/trees | 0.612 (n=1) | 0.087 (n=1) | 0.174 (n=1) | 0.015 (n=1) |
| drift/k1/model | 0.013 (n=1) | 0.004 (n=1) | 0.005 (n=1) | 0.004 (n=1) |
| drift/k5/model | 0.029 (n=1) | 0.018 (n=1) | 0.040 (n=1) | 0.030 (n=1) |
| drift/k10/model | 0.062 (n=1) | 0.029 (n=1) | 0.053 (n=1) | 0.054 (n=1) |
| drift/k1/copy_last | 0.425 (n=1) | 0.558 (n=1) | 0.359 (n=1) | 0.349 (n=1) |
| drift/k5/copy_last | 1.568 (n=1) | 1.625 (n=1) | 1.494 (n=1) | 1.406 (n=1) |
| drift/k10/copy_last | 1.412 (n=1) | 1.398 (n=1) | 1.339 (n=1) | 1.345 (n=1) |
| pdrift/k1/pos_cm/model | 1.677 (n=1) | 2.404 (n=1) | 1.984 (n=1) | 1.763 (n=1) |
| pdrift/k5/pos_cm/model | 2.110 (n=1) | 2.462 (n=1) | 2.129 (n=1) | 1.902 (n=1) |
| pdrift/k10/pos_cm/model | 2.735 (n=1) | 2.546 (n=1) | 2.168 (n=1) | 1.968 (n=1) |
| pdrift/k10/pos_cm/copy_last | 16.278 (n=1) | 16.548 (n=1) | 16.537 (n=1) | 15.693 (n=1) |
| pdrift/k10/pos_cm/reader | 1.102 (n=1) | 2.513 (n=1) | 2.043 (n=1) | 1.455 (n=1) |
| pdrift/k1/pos_self_cm/model | 1.577 (n=1) | 1.370 (n=1) | 1.449 (n=1) | 1.090 (n=1) |
| pdrift/k5/pos_self_cm/model | 2.080 (n=1) | 1.509 (n=1) | 1.667 (n=1) | 1.404 (n=1) |
| pdrift/k10/pos_self_cm/model | 2.729 (n=1) | 1.578 (n=1) | 1.705 (n=1) | 1.493 (n=1) |
| pdrift/k10/pos_self_cm/copy_last | 16.305 (n=1) | 16.641 (n=1) | 16.564 (n=1) | 15.695 (n=1) |
| pdrift/k10/yaw_self_deg/model | 6.322 (n=1) | 6.167 (n=1) | 11.378 (n=1) | 7.313 (n=1) |
| pdrift/k10/yaw_self_deg/copy_last | 11.644 (n=1) | 15.936 (n=1) | 15.111 (n=1) | 16.156 (n=1) |
| health/effective_rank | 60.518 (n=1) | 92.924 (n=1) | 73.529 (n=1) | 124 (n=1) |
| health/dead_slots | 0.000 (n=1) | 0.000 (n=1) | 0.000 (n=1) | 0.000 (n=1) |
| health/redundancy/slots_r2_gt_0.9 | 192 (n=1) | 192 (n=1) | 192 (n=1) | 192 (n=1) |
| health/redundancy/slots_r2_gt_0.99 | 192 (n=1) | 192 (n=1) | 192 (n=1) | 192 (n=1) |
| health/redundancy/pairs_corr_gt_0.9 | 0.000 (n=1) | 0.000 (n=1) | 0.000 (n=1) | 0.000 (n=1) |
| health/redundancy/pcs_90 | 34.000 (n=1) | 60.000 (n=1) | 44.000 (n=1) | 89.000 (n=1) |
| health/redundancy/pcs_99 | 41.000 (n=1) | 73.000 (n=1) | 54.000 (n=1) | 109 (n=1) |
| health/redundancy/loo_pos_droppable | 192 (n=1) | 192 (n=1) | 192 (n=1) | 192 (n=1) |
| health/redundancy/loo_yaw_droppable | 192 (n=1) | 102 (n=1) | 87.000 (n=1) | 101 (n=1) |
| health/redundancy/loo_both_droppable | 192 (n=1) | 102 (n=1) | 87.000 (n=1) | 101 (n=1) |
| drift/k2/copy_last | 1.003 (n=1) | 1.102 (n=1) | 0.863 (n=1) | 0.758 (n=1) |
| drift/k2/model | 0.016 (n=1) | 0.007 (n=1) | 0.010 (n=1) | 0.009 (n=1) |
| drift/k3/copy_last | 1.325 (n=1) | 1.390 (n=1) | 1.209 (n=1) | 1.076 (n=1) |
| drift/k3/model | 0.019 (n=1) | 0.010 (n=1) | 0.017 (n=1) | 0.015 (n=1) |
| drift/k4/copy_last | 1.487 (n=1) | 1.523 (n=1) | 1.392 (n=1) | 1.286 (n=1) |
| drift/k4/model | 0.024 (n=1) | 0.013 (n=1) | 0.027 (n=1) | 0.022 (n=1) |
| drift/k6/copy_last | 1.552 (n=1) | 1.640 (n=1) | 1.498 (n=1) | 1.429 (n=1) |
| drift/k6/model | 0.035 (n=1) | 0.022 (n=1) | 0.050 (n=1) | 0.038 (n=1) |
| drift/k7/copy_last | 1.468 (n=1) | 1.524 (n=1) | 1.409 (n=1) | 1.385 (n=1) |
| drift/k7/model | 0.041 (n=1) | 0.026 (n=1) | 0.057 (n=1) | 0.045 (n=1) |
| drift/k8/copy_last | 1.354 (n=1) | 1.319 (n=1) | 1.288 (n=1) | 1.322 (n=1) |
| drift/k8/model | 0.048 (n=1) | 0.028 (n=1) | 0.060 (n=1) | 0.051 (n=1) |
| drift/k9/copy_last | 1.320 (n=1) | 1.238 (n=1) | 1.253 (n=1) | 1.307 (n=1) |
| drift/k9/model | 0.055 (n=1) | 0.029 (n=1) | 0.056 (n=1) | 0.053 (n=1) |
| drift/note_spread | 190 (n=1) | 191 (n=1) | 190 (n=1) | 193 (n=1) |
| health/median_slot_std | 0.992 (n=1) | 0.989 (n=1) | 0.988 (n=1) | 1.007 (n=1) |
| health/redundancy/constant_slots | 0.000 (n=1) | 0.000 (n=1) | 0.000 (n=1) | 0.000 (n=1) |
| health/redundancy/loo_pos_max_drop | 0.000 (n=1) | 0.001 (n=1) | 0.001 (n=1) | 0.001 (n=1) |
| health/redundancy/loo_yaw_max_drop | 0.003 (n=1) | 0.009 (n=1) | 0.006 (n=1) | 0.022 (n=1) |
| health/redundancy/median_slot_r2 | 0.998 (n=1) | 0.997 (n=1) | 0.998 (n=1) | 0.996 (n=1) |
| health/redundancy/reader_pos_r2 | 0.996 (n=1) | 0.970 (n=1) | 0.983 (n=1) | 0.990 (n=1) |
| health/redundancy/reader_yaw_r2 | 0.735 (n=1) | -0.135 (n=1) | 0.113 (n=1) | -0.170 (n=1) |
| pdrift/k1/pos_cm/copy_last | 4.439 (n=1) | 5.131 (n=1) | 4.884 (n=1) | 4.946 (n=1) |
| pdrift/k1/pos_cm/reader | 1.051 (n=1) | 2.500 (n=1) | 1.918 (n=1) | 1.476 (n=1) |
| pdrift/k1/pos_self_cm/copy_last | 4.473 (n=1) | 5.155 (n=1) | 4.813 (n=1) | 4.749 (n=1) |
| pdrift/k1/yaw_self_deg/copy_last | 4.940 (n=1) | 10.443 (n=1) | 8.700 (n=1) | 7.885 (n=1) |
| pdrift/k1/yaw_self_deg/model | 3.770 (n=1) | 5.084 (n=1) | 6.792 (n=1) | 5.220 (n=1) |
| pdrift/k2/pos_cm/copy_last | 8.069 (n=1) | 8.586 (n=1) | 8.436 (n=1) | 8.618 (n=1) |
| pdrift/k2/pos_cm/model | 1.812 (n=1) | 2.402 (n=1) | 2.029 (n=1) | 1.750 (n=1) |
| pdrift/k2/pos_cm/reader | 1.045 (n=1) | 2.486 (n=1) | 1.980 (n=1) | 1.446 (n=1) |
| pdrift/k2/pos_self_cm/copy_last | 8.185 (n=1) | 9.036 (n=1) | 8.788 (n=1) | 8.671 (n=1) |
| pdrift/k2/pos_self_cm/model | 1.727 (n=1) | 1.412 (n=1) | 1.458 (n=1) | 1.216 (n=1) |
| pdrift/k2/yaw_self_deg/copy_last | 7.762 (n=1) | 13.826 (n=1) | 11.877 (n=1) | 12.019 (n=1) |
| pdrift/k2/yaw_self_deg/model | 4.195 (n=1) | 5.581 (n=1) | 7.252 (n=1) | 5.398 (n=1) |
| pdrift/k3/pos_cm/copy_last | 11.204 (n=1) | 11.641 (n=1) | 11.551 (n=1) | 11.520 (n=1) |
| pdrift/k3/pos_cm/model | 1.872 (n=1) | 2.441 (n=1) | 2.072 (n=1) | 1.804 (n=1) |
| pdrift/k3/pos_cm/reader | 1.064 (n=1) | 2.494 (n=1) | 1.982 (n=1) | 1.457 (n=1) |
| pdrift/k3/pos_self_cm/copy_last | 11.317 (n=1) | 12.082 (n=1) | 11.899 (n=1) | 11.531 (n=1) |
| pdrift/k3/pos_self_cm/model | 1.777 (n=1) | 1.487 (n=1) | 1.517 (n=1) | 1.281 (n=1) |
| pdrift/k3/yaw_self_deg/copy_last | 8.684 (n=1) | 16.124 (n=1) | 13.380 (n=1) | 13.456 (n=1) |
| pdrift/k3/yaw_self_deg/model | 4.498 (n=1) | 5.608 (n=1) | 7.686 (n=1) | 5.403 (n=1) |
| pdrift/k4/pos_cm/copy_last | 13.827 (n=1) | 14.219 (n=1) | 14.159 (n=1) | 13.735 (n=1) |
| pdrift/k4/pos_cm/model | 1.963 (n=1) | 2.438 (n=1) | 2.105 (n=1) | 1.806 (n=1) |
| pdrift/k4/pos_cm/reader | 1.049 (n=1) | 2.469 (n=1) | 1.978 (n=1) | 1.390 (n=1) |
| pdrift/k4/pos_self_cm/copy_last | 13.932 (n=1) | 14.573 (n=1) | 14.379 (n=1) | 13.755 (n=1) |
| pdrift/k4/pos_self_cm/model | 1.897 (n=1) | 1.478 (n=1) | 1.519 (n=1) | 1.344 (n=1) |
| pdrift/k4/yaw_self_deg/copy_last | 8.665 (n=1) | 16.545 (n=1) | 14.194 (n=1) | 14.858 (n=1) |
| pdrift/k4/yaw_self_deg/model | 4.566 (n=1) | 5.924 (n=1) | 8.481 (n=1) | 5.781 (n=1) |
| pdrift/k5/pos_cm/copy_last | 15.737 (n=1) | 16.106 (n=1) | 16.048 (n=1) | 15.330 (n=1) |
| pdrift/k5/pos_cm/reader | 1.089 (n=1) | 2.482 (n=1) | 1.989 (n=1) | 1.460 (n=1) |
| pdrift/k5/pos_self_cm/copy_last | 15.837 (n=1) | 16.389 (n=1) | 16.211 (n=1) | 15.309 (n=1) |
| pdrift/k5/yaw_self_deg/copy_last | 8.993 (n=1) | 17.292 (n=1) | 15.243 (n=1) | 16.076 (n=1) |
| pdrift/k5/yaw_self_deg/model | 5.118 (n=1) | 5.927 (n=1) | 9.980 (n=1) | 6.455 (n=1) |
| pdrift/k6/pos_cm/copy_last | 16.796 (n=1) | 17.109 (n=1) | 17.086 (n=1) | 16.159 (n=1) |
| pdrift/k6/pos_cm/model | 2.278 (n=1) | 2.626 (n=1) | 2.151 (n=1) | 1.978 (n=1) |
| pdrift/k6/pos_cm/reader | 1.126 (n=1) | 2.635 (n=1) | 2.063 (n=1) | 1.496 (n=1) |
| pdrift/k6/pos_self_cm/copy_last | 16.847 (n=1) | 17.279 (n=1) | 17.203 (n=1) | 16.113 (n=1) |
| pdrift/k6/pos_self_cm/model | 2.207 (n=1) | 1.573 (n=1) | 1.622 (n=1) | 1.451 (n=1) |
| pdrift/k6/yaw_self_deg/copy_last | 10.723 (n=1) | 16.993 (n=1) | 16.174 (n=1) | 16.551 (n=1) |
| pdrift/k6/yaw_self_deg/model | 5.390 (n=1) | 6.636 (n=1) | 10.637 (n=1) | 6.740 (n=1) |
| pdrift/k7/pos_cm/copy_last | 16.959 (n=1) | 17.228 (n=1) | 17.241 (n=1) | 16.368 (n=1) |
| pdrift/k7/pos_cm/model | 2.512 (n=1) | 2.744 (n=1) | 2.161 (n=1) | 2.018 (n=1) |
| pdrift/k7/pos_cm/reader | 1.188 (n=1) | 2.715 (n=1) | 2.001 (n=1) | 1.505 (n=1) |
| pdrift/k7/pos_self_cm/copy_last | 16.980 (n=1) | 17.308 (n=1) | 17.285 (n=1) | 16.292 (n=1) |
| pdrift/k7/pos_self_cm/model | 2.432 (n=1) | 1.620 (n=1) | 1.699 (n=1) | 1.480 (n=1) |
| pdrift/k7/yaw_self_deg/copy_last | 11.929 (n=1) | 16.664 (n=1) | 16.048 (n=1) | 16.490 (n=1) |
| pdrift/k7/yaw_self_deg/model | 5.671 (n=1) | 6.773 (n=1) | 10.610 (n=1) | 7.147 (n=1) |
| pdrift/k8/pos_cm/copy_last | 16.586 (n=1) | 16.825 (n=1) | 16.860 (n=1) | 16.136 (n=1) |
| pdrift/k8/pos_cm/model | 2.638 (n=1) | 2.712 (n=1) | 2.171 (n=1) | 1.985 (n=1) |
| pdrift/k8/pos_cm/reader | 1.145 (n=1) | 2.699 (n=1) | 2.020 (n=1) | 1.470 (n=1) |
| pdrift/k8/pos_self_cm/copy_last | 16.600 (n=1) | 16.801 (n=1) | 16.817 (n=1) | 16.103 (n=1) |
| pdrift/k8/pos_self_cm/model | 2.546 (n=1) | 1.630 (n=1) | 1.708 (n=1) | 1.500 (n=1) |
| pdrift/k8/yaw_self_deg/copy_last | 11.918 (n=1) | 15.170 (n=1) | 15.672 (n=1) | 16.344 (n=1) |
| pdrift/k8/yaw_self_deg/model | 6.243 (n=1) | 6.304 (n=1) | 11.012 (n=1) | 7.444 (n=1) |
| pdrift/k9/pos_cm/copy_last | 16.375 (n=1) | 16.607 (n=1) | 16.632 (n=1) | 15.879 (n=1) |
| pdrift/k9/pos_cm/model | 2.708 (n=1) | 2.673 (n=1) | 2.233 (n=1) | 1.993 (n=1) |
| pdrift/k9/pos_cm/reader | 1.103 (n=1) | 2.670 (n=1) | 2.084 (n=1) | 1.463 (n=1) |
| pdrift/k9/pos_self_cm/copy_last | 16.374 (n=1) | 16.547 (n=1) | 16.549 (n=1) | 15.836 (n=1) |
| pdrift/k9/pos_self_cm/model | 2.653 (n=1) | 1.595 (n=1) | 1.760 (n=1) | 1.508 (n=1) |
| pdrift/k9/yaw_self_deg/copy_last | 11.979 (n=1) | 15.011 (n=1) | 15.418 (n=1) | 15.673 (n=1) |
| pdrift/k9/yaw_self_deg/model | 6.334 (n=1) | 6.429 (n=1) | 10.934 (n=1) | 7.535 (n=1) |
| plan/all/n | 200 (n=1) | 200 (n=1) | 200 (n=1) | 200 (n=1) |
| plan/must_move/n | 125 (n=1) | 125 (n=1) | 125 (n=1) | 125 (n=1) |
| plan/turn_needed/n | 48.000 (n=1) | 48.000 (n=1) | 48.000 (n=1) | 48.000 (n=1) |
| probe/cube_pos_x/knn | 0.951 (n=1) | 0.967 (n=1) | 0.979 (n=1) | 0.969 (n=1) |
| probe/cube_pos_x/linear | 0.996 (n=1) | 0.981 (n=1) | 0.990 (n=1) | 0.991 (n=1) |
| probe/cube_pos_x/trees | 0.979 (n=1) | 0.964 (n=1) | 0.977 (n=1) | 0.953 (n=1) |
| probe/cube_pos_y/knn | 0.986 (n=1) | 0.972 (n=1) | 0.981 (n=1) | 0.989 (n=1) |
| probe/cube_pos_y/linear | 0.996 (n=1) | 0.966 (n=1) | 0.972 (n=1) | 0.993 (n=1) |
| probe/cube_pos_y/trees | 0.984 (n=1) | 0.962 (n=1) | 0.965 (n=1) | 0.953 (n=1) |
| probe/cube_pos_z/knn | 0.991 (n=1) | 0.962 (n=1) | 0.981 (n=1) | 0.819 (n=1) |
| probe/cube_pos_z/linear | 0.995 (n=1) | 0.967 (n=1) | 0.992 (n=1) | 0.989 (n=1) |
| probe/cube_pos_z/trees | 0.983 (n=1) | 0.965 (n=1) | 0.979 (n=1) | 0.963 (n=1) |
| probe/cube_yaw_cos4x/knn | 0.634 (n=1) | -0.318 (n=1) | -0.042 (n=1) | -0.224 (n=1) |
| probe/cube_yaw_cos4x/linear | 0.712 (n=1) | -0.173 (n=1) | 0.272 (n=1) | 0.184 (n=1) |
| probe/cube_yaw_cos4x/trees | 0.721 (n=1) | -0.214 (n=1) | 0.194 (n=1) | 0.050 (n=1) |
| probe/cube_yaw_sin4x/knn | 0.670 (n=1) | -0.116 (n=1) | -0.071 (n=1) | -0.509 (n=1) |
| probe/cube_yaw_sin4x/linear | 0.761 (n=1) | -0.114 (n=1) | -0.074 (n=1) | -0.518 (n=1) |
| probe/cube_yaw_sin4x/trees | 0.750 (n=1) | -0.038 (n=1) | 0.015 (n=1) | -0.423 (n=1) |
| probe/gripper_open/knn | 0.977 (n=1) | 0.780 (n=1) | 0.907 (n=1) | 0.845 (n=1) |
| probe/gripper_open/linear | 0.989 (n=1) | 0.842 (n=1) | 0.924 (n=1) | 0.922 (n=1) |
| probe/gripper_open/trees | 0.964 (n=1) | 0.826 (n=1) | 0.928 (n=1) | 0.884 (n=1) |
| probe/gripper_yaw_cos2x/knn | 0.964 (n=1) | 0.194 (n=1) | 0.567 (n=1) | 0.189 (n=1) |
| probe/gripper_yaw_cos2x/linear | 0.994 (n=1) | 0.745 (n=1) | 0.860 (n=1) | 0.820 (n=1) |
| probe/gripper_yaw_cos2x/trees | 0.983 (n=1) | 0.654 (n=1) | 0.833 (n=1) | 0.711 (n=1) |
| probe/gripper_yaw_sin2x/knn | 0.957 (n=1) | -0.119 (n=1) | -0.106 (n=1) | -0.368 (n=1) |
| probe/gripper_yaw_sin2x/linear | 0.993 (n=1) | -0.116 (n=1) | 0.030 (n=1) | -0.200 (n=1) |
| probe/gripper_yaw_sin2x/trees | 0.980 (n=1) | -0.083 (n=1) | -0.077 (n=1) | -0.238 (n=1) |
| probe/rel_yaw_cos4x/knn | 0.374 (n=1) | 0.390 (n=1) | 0.334 (n=1) | 0.161 (n=1) |
| probe/rel_yaw_cos4x/linear | 0.454 (n=1) | 0.407 (n=1) | 0.423 (n=1) | 0.371 (n=1) |
| probe/rel_yaw_cos4x/trees | 0.338 (n=1) | 0.313 (n=1) | 0.250 (n=1) | 0.248 (n=1) |
| probe/rel_yaw_sin4x/knn | -0.045 (n=1) | -0.098 (n=1) | -0.099 (n=1) | -0.261 (n=1) |
| probe/rel_yaw_sin4x/linear | 0.002 (n=1) | 0.005 (n=1) | -0.019 (n=1) | -0.039 (n=1) |
| probe/rel_yaw_sin4x/trees | -0.098 (n=1) | -0.112 (n=1) | -0.172 (n=1) | -0.258 (n=1) |

## Arm notes

- **cube-sigreg-idm-sur**: SUR old rule (its weight went to 0 by ~step 4k, so effectively off), 1 seed
- **cube-sigreg-none-sur**: SUR old rule (its weight went to 0 by ~step 4k, so effectively off), 1 seed

## Drift rule (CLAUDE.md)

- cube-sigreg-idm-sur vs cube-sigreg-none: rotation probe +0.527, drift k=10 +0.033: **not a win** (probes up, drift worse); imagination drift in cube position k=10 +1.15 cm: **not a win** (probes up, drift worse)
- cube-sigreg-none-sur vs cube-sigreg-none: rotation probe +0.123, drift k=10 +0.024: **not a win** (probes up, drift worse); imagination drift in cube position k=10 +0.13 cm: **not a win** (probes up, drift worse)
- published quentinll/lewm-cube vs cube-sigreg-none: rotation probe -0.023, drift k=10 +0.026: ok by the drift rule; imagination drift in cube position k=10 -0.09 cm: ok by the drift rule
