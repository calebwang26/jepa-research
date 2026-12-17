# Evaluation summary

Mean ± 95% CI over seeds (t-distribution). Planning success in %. Drift: error of the imagined note k steps ahead, divided by the spread of real notes (0 = perfect, 1 = no better than the average note); copy_last = always guessing the last real note.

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
| health/effective_rank | 60.518 (n=1) | 92.924 (n=1) | 73.529 (n=1) | 124 (n=1) |
| health/dead_slots | 0.000 (n=1) | 0.000 (n=1) | 0.000 (n=1) | 0.000 (n=1) |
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

- cube-sigreg-idm-sur vs cube-sigreg-none: rotation probe +0.527, drift k=10 +0.033: **not a win** (probes up, drift worse)
- cube-sigreg-none-sur vs cube-sigreg-none: rotation probe +0.123, drift k=10 +0.024: **not a win** (probes up, drift worse)
- published quentinll/lewm-cube vs cube-sigreg-none: rotation probe -0.023, drift k=10 +0.026: ok by the drift rule
