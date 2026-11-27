Kuhn: exact expected chips per hand won by the row player against the column player, averaged over both seats and over seeds.

| row vs column | Random | Always bet | CFR+ | Tabular Q-learning | REINFORCE | DQN | NFSP |
|---|---|---|---|---|---|---|---|
| Random | - | -0.375 | -0.148 | -0.017 | -0.146 | -0.167 | -0.149 |
| Always bet | +0.375 | - | -0.111 | +0.000 | -0.162 | -0.067 | -0.119 |
| CFR+ | +0.148 | +0.111 | - | +0.043 | +0.000 | +0.006 | +0.001 |
| Tabular Q-learning | +0.017 | +0.000 | -0.043 | - | -0.037 | -0.017 | -0.040 |
| REINFORCE | +0.146 | +0.162 | -0.000 | +0.037 | - | +0.036 | +0.003 |
| DQN | +0.167 | +0.067 | -0.006 | +0.017 | -0.036 | - | -0.006 |
| NFSP | +0.149 | +0.119 | -0.001 | +0.040 | -0.003 | +0.006 | - |
