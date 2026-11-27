Tuning grid on the two tuning seeds (100, 101), scored on each method's own policy. Selection used the mean of the last 5 checkpoints.

| Game | Method | Setting | Mean of last 5 checkpoints | Final | Chosen |
|---|---|---|---|---|---|
| kuhn | Tabular Q-learning | alpha=0.1 | 0.217 | 0.250 |  |
| kuhn | Tabular Q-learning | alpha=0.02 | 0.200 | 0.167 |  |
| kuhn | Tabular Q-learning | alpha=0.5 | 0.167 | 0.167 | yes |
| kuhn | REINFORCE | lr=0.05 | 0.256 | 0.208 |  |
| kuhn | REINFORCE | lr=0.01 | 0.182 | 0.185 | yes |
| kuhn | REINFORCE | lr=0.2 | 0.208 | 0.167 |  |
| kuhn | DQN | lr=0.1 | 0.275 | 0.250 | yes |
| kuhn | DQN | lr=0.01 | 0.317 | 0.292 |  |
| kuhn | DQN | eps_start=0.2,lr=0.1 | 0.283 | 0.250 |  |
| kuhn | NFSP | lr=0.1,sl_lr=0.005 | 0.102 | 0.084 |  |
| kuhn | NFSP | lr=0.01,sl_lr=0.005 | 0.136 | 0.109 |  |
| kuhn | NFSP | lr=0.1,sl_lr=0.01 | 0.098 | 0.077 | yes |
| kuhn | NFSP | lr=0.01,sl_lr=0.01 | 0.144 | 0.113 |  |
| leduc | Tabular Q-learning | alpha=0.1 | 1.127 | 1.227 | yes |
| leduc | Tabular Q-learning | alpha=0.02 | 1.255 | 1.160 |  |
| leduc | Tabular Q-learning | alpha=0.5 | 1.854 | 1.790 |  |
| leduc | REINFORCE | lr=0.05 | 1.258 | 1.344 |  |
| leduc | REINFORCE | lr=0.01 | 1.239 | 1.073 | yes |
| leduc | REINFORCE | lr=0.2 | 1.563 | 1.555 |  |
| leduc | DQN | lr=0.1 | 2.379 | 2.135 |  |
| leduc | DQN | lr=0.01 | 1.955 | 1.729 | yes |
| leduc | DQN | eps_start=0.2,lr=0.1 | 2.341 | 1.885 |  |
| leduc | NFSP | lr=0.1,sl_lr=0.005 | 0.443 | 0.368 |  |
| leduc | NFSP | lr=0.01,sl_lr=0.005 | 0.451 | 0.359 |  |
| leduc | NFSP | lr=0.1,sl_lr=0.01 | 0.316 | 0.263 | yes |
| leduc | NFSP | lr=0.01,sl_lr=0.01 | 0.410 | 0.261 |  |
