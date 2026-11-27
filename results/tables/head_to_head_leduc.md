Leduc: exact expected chips per hand won by the row player against the column player, averaged over both seats and over seeds.

| row vs column | Random | Always bet | CFR+ | Tabular Q-learning | REINFORCE | DQN | NFSP |
|---|---|---|---|---|---|---|---|
| Random | - | -1.899 | -0.707 | -0.532 | -0.883 | -0.478 | -0.901 |
| Always bet | +1.899 | - | -0.335 | -0.202 | -0.820 | +0.003 | -1.013 |
| CFR+ | +0.707 | +0.335 | - | +0.144 | +0.046 | +0.213 | +0.049 |
| Tabular Q-learning | +0.532 | +0.202 | -0.144 | - | -0.110 | +0.042 | -0.136 |
| REINFORCE | +0.883 | +0.820 | -0.046 | +0.110 | - | +0.282 | -0.044 |
| DQN | +0.478 | -0.003 | -0.213 | -0.042 | -0.282 | - | -0.119 |
| NFSP | +0.901 | +1.013 | -0.049 | +0.136 | +0.044 | +0.119 | - |
