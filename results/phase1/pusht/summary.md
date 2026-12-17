# Headroom check: pusht

Model `quentinll/lewm-pusht`, 12573 frames from 500 episodes (every 5th frame). Probes: 80/20 split **by episode**. Encoding took 86s.

| | trained z | trained CLS | random-init z |
|---|---|---|---|
| effective_rank | 116 | 89 | 70.8 |
| dead_slots | 0 | 0 | 0 |
| state_explains_z_r2 | 0.564 | 0.707 | 0.202 |

| target | trained z | trained CLS | random-init z | shuffled control |
|---|---|---|---|---|
| state[0] | 0.957 | 0.960 | 0.228 | -0.010 |
| state[1] | 0.943 | 0.953 | 0.207 | -0.011 |
| state[2] | 0.980 | 0.987 | 0.143 | -0.009 |
| state[3] | 0.974 | 0.987 | 0.217 | -0.010 |
| state[4] | 0.812 | 0.864 | 0.172 | -0.013 |
| state[5] | 0.169 | 0.173 | 0.009 | -0.011 |
| state[6] | 0.215 | 0.219 | 0.012 | -0.009 |
| state4_cos[0] | 0.919 | 0.950 | 0.062 | -0.005 |
| state4_cos_from2notes[0] | 0.922 |  | 0.068 | -0.016 |
| state4_cos_velocity[0] | 0.693 |  | 0.018 | -0.017 |
| state4_sin[0] | 0.896 | 0.958 | 0.107 | -0.014 |
| state4_sin_from2notes[0] | 0.904 |  | 0.091 | -0.019 |
| state4_sin_velocity[0] | 0.667 |  | 0.037 | -0.023 |
| state_from2notes[0] | 0.965 |  | 0.259 | -0.022 |
| state_from2notes[1] | 0.952 |  | 0.226 | -0.015 |
| state_from2notes[2] | 0.981 |  | 0.143 | -0.025 |
| state_from2notes[3] | 0.977 |  | 0.224 | -0.009 |
| state_from2notes[4] | 0.811 |  | 0.161 | -0.016 |
| state_from2notes[5] | 0.625 |  | 0.015 | -0.020 |
| state_from2notes[6] | 0.581 |  | -0.001 | -0.016 |
| state_velocity[0] | 0.874 |  | 0.018 | -0.018 |
| state_velocity[1] | 0.849 |  | 0.015 | -0.015 |
| state_velocity[2] | 0.847 |  | 0.097 | -0.013 |
| state_velocity[3] | 0.868 |  | 0.098 | -0.008 |
| state_velocity[4] | 0.297 |  | 0.006 | -0.019 |
| state_velocity[5] | 0.187 |  | -0.001 | -0.022 |
| state_velocity[6] | 0.171 |  | -0.006 | -0.014 |

`_velocity` = change over one model step, `_from2notes` = the value itself; both read from two consecutive notes [z_{t-1}, z_t] (layer `z_pair`), like the predictor sees.
