# Headroom check: cube

Model `quentinll/lewm-cube`, 20500 frames from 500 episodes (every 5th frame). Probes: 80/20 split **by episode**. Encoding took 403s.

| | trained z | trained CLS | random-init z |
|---|---|---|---|
| effective_rank | 126 | 85 | 54.4 |
| dead_slots | 0 | 0 | 0 |
| state_explains_z_r2 | 0.228 | 0.465 | 0.71 |

| target | trained z | trained CLS | random-init z | shuffled control |
|---|---|---|---|---|
| observation[0] | 0.968 | 0.988 | 0.845 | -0.006 |
| observation[1] | 0.969 | 0.990 | 0.901 | -0.011 |
| observation[2] | 0.983 | 0.990 | 0.815 | -0.003 |
| observation[3] | 0.966 | 0.979 | 0.855 | -0.006 |
| observation[4] | -0.009 | -0.003 | 0.003 | -0.008 |
| observation[5] | -0.079 | -0.062 | 0.008 | -0.007 |
| observation[6] | 0.026 | 0.041 | 0.021 | -0.005 |
| observation[7] | 0.024 | 0.188 | 0.072 | -0.010 |
| observation[8] | 0.013 | 0.193 | 0.065 | -0.005 |
| observation[9] | 0.028 | 0.299 | 0.108 | -0.007 |
| observation[10] | 0.000 | 0.011 | 0.001 | -0.011 |
| observation[11] | 0.000 | 0.004 | 0.007 | -0.014 |
| observation[12] | 0.986 | 0.990 | 0.868 | -0.006 |
| observation[13] | 0.967 | 0.988 | 0.887 | -0.006 |
| observation[14] | 0.979 | 0.992 | 0.887 | -0.006 |
| observation[15] | -0.134 | -0.101 | -0.010 | -0.003 |
| observation[16] | -0.132 | -0.121 | -0.012 | -0.009 |
| observation[17] | 0.923 | 0.956 | 0.195 | -0.004 |
| observation[18] | 0.829 | 0.865 | 0.148 | -0.006 |
| observation[19] | 0.993 | 0.995 | 0.791 | -0.008 |
| observation[20] | 0.994 | 0.994 | 0.842 | -0.007 |
| observation[21] | 0.990 | 0.993 | 0.367 | -0.009 |
| observation[22] | 0.008 | -0.016 | -0.034 | -0.009 |
| observation[23] | 0.038 | 0.122 | 0.041 | -0.008 |
| observation[24] | -0.002 | 0.019 | -0.004 | -0.007 |
| observation[25] | -0.194 | -0.134 | -0.037 | -0.007 |
| observation[26] | -0.142 | -0.098 | -0.032 | -0.009 |
| observation[27] | -0.012 | -0.023 | -0.045 | -0.007 |
| observation_from2notes[0] | 0.976 |  | 0.886 | -0.008 |
| observation_from2notes[1] | 0.974 |  | 0.913 | -0.010 |
| observation_from2notes[2] | 0.986 |  | 0.860 | -0.009 |
| observation_from2notes[3] | 0.981 |  | 0.875 | -0.005 |
| observation_from2notes[4] | 0.037 |  | 0.004 | -0.013 |
| observation_from2notes[5] | -0.081 |  | -0.004 | -0.015 |
| observation_from2notes[6] | 0.480 |  | 0.137 | -0.012 |
| observation_from2notes[7] | 0.745 |  | 0.572 | -0.013 |
| observation_from2notes[8] | 0.720 |  | 0.408 | -0.010 |
| observation_from2notes[9] | 0.771 |  | 0.617 | -0.013 |
| observation_from2notes[10] | 0.045 |  | 0.002 | -0.021 |
| observation_from2notes[11] | 0.135 |  | 0.031 | -0.014 |
| observation_from2notes[12] | 0.991 |  | 0.900 | -0.010 |
| observation_from2notes[13] | 0.976 |  | 0.919 | -0.007 |
| observation_from2notes[14] | 0.983 |  | 0.905 | -0.005 |
| observation_from2notes[15] | -0.149 |  | -0.013 | -0.014 |
| observation_from2notes[16] | -0.137 |  | -0.023 | -0.012 |
| observation_from2notes[17] | 0.930 |  | 0.236 | -0.007 |
| observation_from2notes[18] | 0.840 |  | 0.195 | -0.005 |
| observation_from2notes[19] | 0.995 |  | 0.844 | -0.011 |
| observation_from2notes[20] | 0.995 |  | 0.895 | -0.005 |
| observation_from2notes[21] | 0.991 |  | 0.448 | -0.005 |
| observation_from2notes[22] | 0.002 |  | -0.037 | -0.014 |
| observation_from2notes[23] | 0.414 |  | 0.180 | -0.015 |
| observation_from2notes[24] | 0.055 |  | 0.014 | -0.010 |
| observation_from2notes[25] | -0.195 |  | -0.059 | -0.011 |
| observation_from2notes[26] | -0.145 |  | -0.048 | -0.010 |
| observation_from2notes[27] | -0.021 |  | -0.063 | -0.011 |
| observation_velocity[0] | 0.691 |  | 0.207 | -0.012 |
| observation_velocity[1] | 0.921 |  | 0.705 | -0.014 |
| observation_velocity[2] | 0.948 |  | 0.506 | -0.006 |
| observation_velocity[3] | 0.962 |  | 0.753 | -0.011 |
| observation_velocity[4] | 0.010 |  | -0.002 | -0.010 |
| observation_velocity[5] | 0.151 |  | 0.037 | -0.012 |
| observation_velocity[6] | 0.080 |  | 0.032 | -0.012 |
| observation_velocity[7] | 0.326 |  | 0.234 | -0.008 |
| observation_velocity[8] | 0.328 |  | 0.203 | -0.011 |
| observation_velocity[9] | 0.427 |  | 0.382 | -0.010 |
| observation_velocity[10] | 0.007 |  | 0.002 | -0.021 |
| observation_velocity[11] | 0.026 |  | 0.013 | -0.013 |
| observation_velocity[12] | 0.928 |  | 0.444 | -0.009 |
| observation_velocity[13] | 0.684 |  | 0.258 | -0.008 |
| observation_velocity[14] | 0.972 |  | 0.799 | -0.009 |
| observation_velocity[15] | -0.000 |  | 0.001 | -0.009 |
| observation_velocity[16] | -0.003 |  | -0.006 | -0.008 |
| observation_velocity[17] | 0.527 |  | 0.086 | -0.007 |
| observation_velocity[18] | 0.159 |  | 0.002 | -0.006 |
| observation_velocity[19] | 0.927 |  | 0.189 | -0.007 |
| observation_velocity[20] | 0.823 |  | 0.057 | -0.008 |
| observation_velocity[21] | 0.972 |  | 0.375 | -0.010 |
| observation_velocity[22] | -0.010 |  | -0.007 | -0.011 |
| observation_velocity[23] | 0.330 |  | 0.140 | -0.009 |
| observation_velocity[24] | 0.043 |  | 0.013 | -0.020 |
| observation_velocity[25] | -0.018 |  | -0.006 | -0.017 |
| observation_velocity[26] | -0.010 |  | -0.007 | -0.013 |
| observation_velocity[27] | -0.027 |  | -0.013 | -0.014 |
| privileged_block_0_pos[0] | 0.993 | 0.995 | 0.791 | -0.008 |
| privileged_block_0_pos[1] | 0.994 | 0.994 | 0.842 | -0.007 |
| privileged_block_0_pos[2] | 0.990 | 0.993 | 0.367 | -0.009 |
| privileged_block_0_pos_from2notes[0] | 0.995 |  | 0.844 | -0.011 |
| privileged_block_0_pos_from2notes[1] | 0.995 |  | 0.895 | -0.005 |
| privileged_block_0_pos_from2notes[2] | 0.991 |  | 0.448 | -0.005 |
| privileged_block_0_pos_velocity[0] | 0.927 |  | 0.189 | -0.007 |
| privileged_block_0_pos_velocity[1] | 0.823 |  | 0.057 | -0.008 |
| privileged_block_0_pos_velocity[2] | 0.972 |  | 0.375 | -0.010 |
| privileged_block_0_yaw0_cos4x[0] | 0.196 | 0.326 | -0.046 | -0.008 |
| privileged_block_0_yaw0_cos4x_from2notes[0] | 0.228 |  | -0.052 | -0.015 |
| privileged_block_0_yaw0_cos4x_velocity[0] | -0.017 |  | -0.001 | -0.009 |
| privileged_block_0_yaw0_sin4x[0] | -0.060 | -0.040 | -0.041 | -0.005 |
| privileged_block_0_yaw0_sin4x_from2notes[0] | -0.070 |  | -0.034 | -0.006 |
| privileged_block_0_yaw0_sin4x_velocity[0] | -0.011 |  | -0.010 | -0.015 |
| privileged_target_block_pos[0] | 0.521 | 0.530 | 0.436 | -0.008 |
| privileged_target_block_pos[1] | 0.622 | 0.640 | 0.555 | -0.006 |
| privileged_target_block_pos_from2notes[0] | 0.583 |  | 0.469 | -0.009 |
| privileged_target_block_pos_from2notes[1] | 0.668 |  | 0.588 | -0.005 |

`_velocity` = change over one model step, `_from2notes` = the value itself; both read from two consecutive notes [z_{t-1}, z_t] (layer `z_pair`), like the predictor sees.
