# Evaluation summary

Mean ± 95% CI over seeds (t-distribution). Planning success in %. Drift: error of the imagined note k steps ahead, divided by the spread of real notes (0 = perfect, 1 = no better than the average note); copy_last = always guessing the last real note.

| metric | published quentinll/lewm-cube |
|---|---|
| plan/all/success | 60.0 (n=1) |
| plan/must_move/success | 36.0 (n=1) |
| plan/turn_needed/success | 20.8 (n=1) |
| probe/rotation_mean/linear | 0.103 (n=1) |
| probe/rotation_mean/knn | -0.169 (n=1) |
| probe/rotation_mean/trees | 0.015 (n=1) |
| drift/k1/model | 0.004 (n=1) |
| drift/k5/model | 0.030 (n=1) |
| drift/k10/model | 0.054 (n=1) |
| drift/k1/copy_last | 0.349 (n=1) |
| drift/k5/copy_last | 1.406 (n=1) |
| drift/k10/copy_last | 1.345 (n=1) |
| health/effective_rank | 124 (n=1) |
| health/dead_slots | 0.000 (n=1) |
| drift/k2/copy_last | 0.758 (n=1) |
| drift/k2/model | 0.009 (n=1) |
| drift/k3/copy_last | 1.076 (n=1) |
| drift/k3/model | 0.015 (n=1) |
| drift/k4/copy_last | 1.286 (n=1) |
| drift/k4/model | 0.022 (n=1) |
| drift/k6/copy_last | 1.429 (n=1) |
| drift/k6/model | 0.038 (n=1) |
| drift/k7/copy_last | 1.385 (n=1) |
| drift/k7/model | 0.045 (n=1) |
| drift/k8/copy_last | 1.322 (n=1) |
| drift/k8/model | 0.051 (n=1) |
| drift/k9/copy_last | 1.307 (n=1) |
| drift/k9/model | 0.053 (n=1) |
| drift/note_spread | 193 (n=1) |
| health/median_slot_std | 1.007 (n=1) |
| plan/all/n | 200 (n=1) |
| plan/must_move/n | 125 (n=1) |
| plan/turn_needed/n | 48.000 (n=1) |
| probe/cube_pos_x/knn | 0.969 (n=1) |
| probe/cube_pos_x/linear | 0.991 (n=1) |
| probe/cube_pos_x/trees | 0.953 (n=1) |
| probe/cube_pos_y/knn | 0.989 (n=1) |
| probe/cube_pos_y/linear | 0.993 (n=1) |
| probe/cube_pos_y/trees | 0.953 (n=1) |
| probe/cube_pos_z/knn | 0.819 (n=1) |
| probe/cube_pos_z/linear | 0.989 (n=1) |
| probe/cube_pos_z/trees | 0.963 (n=1) |
| probe/cube_yaw_cos4x/knn | -0.224 (n=1) |
| probe/cube_yaw_cos4x/linear | 0.184 (n=1) |
| probe/cube_yaw_cos4x/trees | 0.050 (n=1) |
| probe/cube_yaw_sin4x/knn | -0.509 (n=1) |
| probe/cube_yaw_sin4x/linear | -0.518 (n=1) |
| probe/cube_yaw_sin4x/trees | -0.423 (n=1) |
| probe/gripper_open/knn | 0.845 (n=1) |
| probe/gripper_open/linear | 0.922 (n=1) |
| probe/gripper_open/trees | 0.884 (n=1) |
| probe/gripper_yaw_cos2x/knn | 0.189 (n=1) |
| probe/gripper_yaw_cos2x/linear | 0.820 (n=1) |
| probe/gripper_yaw_cos2x/trees | 0.711 (n=1) |
| probe/gripper_yaw_sin2x/knn | -0.368 (n=1) |
| probe/gripper_yaw_sin2x/linear | -0.200 (n=1) |
| probe/gripper_yaw_sin2x/trees | -0.238 (n=1) |
| probe/rel_yaw_cos4x/knn | 0.161 (n=1) |
| probe/rel_yaw_cos4x/linear | 0.371 (n=1) |
| probe/rel_yaw_cos4x/trees | 0.248 (n=1) |
| probe/rel_yaw_sin4x/knn | -0.261 (n=1) |
| probe/rel_yaw_sin4x/linear | -0.039 (n=1) |
| probe/rel_yaw_sin4x/trees | -0.258 (n=1) |

## Drift rule (CLAUDE.md)

