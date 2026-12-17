# Headroom check: tworoom

Model `quentinll/lewm-tworooms`, 9525 frames from 500 episodes (every 5th frame). Probes: 80/20 split **by episode**. Encoding took 90s.

| | trained z | trained CLS | random-init z |
|---|---|---|---|
| effective_rank | 115 | 65.4 | 30.4 |
| dead_slots | 0 | 0 | 0 |
| state_explains_z_r2 | 0.986 | 0.992 | 0.92 |

| target | trained z | trained CLS | random-init z | shuffled control |
|---|---|---|---|---|
| distance_to_target[0] | 0.073 | 0.085 | 0.068 | -0.010 |
| distance_to_target_velocity[0] | 0.265 |  | 0.148 | -0.031 |
| pos_agent[0] | 0.996 | 0.995 | 0.832 | -0.006 |
| pos_agent[1] | 0.985 | 0.990 | 0.852 | -0.017 |
| pos_agent_velocity[0] | 0.930 |  | 0.274 | -0.015 |
| pos_agent_velocity[1] | 0.812 |  | 0.367 | -0.024 |
| pos_target[0] | 0.103 | 0.106 | 0.088 | -0.008 |
| pos_target[1] | -0.036 | -0.018 | -0.026 | -0.013 |

Velocity rows use two consecutive notes [z_{t-1}, z_t] (layer `z_pair`).
