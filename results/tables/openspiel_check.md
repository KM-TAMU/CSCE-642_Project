Our evaluator against OpenSpiel on the same policies (difference covers exploitability and game value).

| Game | Policy | Our exploitability | OpenSpiel | Largest difference |
|---|---|---|---|---|
| kuhn | uniform random | 0.45833333 | 0.45833333 | 2.8e-17 |
| kuhn | always bet | 0.33333333 | 0.33333333 | 5.6e-17 |
| kuhn | random stochastic | 0.66647411 | 0.66647411 | 2.8e-17 |
| kuhn | CFR+ average | 0.00000963 | 0.00000963 | 5.6e-17 |
| kuhn | q_learning greedy (seed 0) | 0.16666667 | 0.16666667 | 2.8e-17 |
| kuhn | q_learning time_average (seed 0) | 0.15875467 | 0.15875467 | 5.6e-17 |
| kuhn | reinforce current (seed 0) | 0.15702761 | 0.15702761 | 5.6e-17 |
| kuhn | reinforce time_average (seed 0) | 0.00560360 | 0.00560360 | 8.3e-17 |
| kuhn | dqn greedy (seed 0) | 0.25000000 | 0.25000000 | 2.8e-17 |
| kuhn | dqn time_average (seed 0) | 0.10689017 | 0.10689017 | 2.8e-17 |
| kuhn | nfsp average_network (seed 0) | 0.00552774 | 0.00552774 | 1.4e-17 |
| kuhn | nfsp greedy_best_response (seed 0) | 0.16666667 | 0.16666667 | 0.0e+00 |
| leduc | uniform random | 2.37361111 | 2.37361111 | 8.9e-16 |
| leduc | always bet | 2.36666667 | 2.36666667 | 8.9e-16 |
| leduc | random stochastic | 2.60856206 | 2.60856206 | 5.2e-17 |
| leduc | CFR+ average | 0.00007886 | 0.00007886 | 1.2e-16 |
| leduc | q_learning greedy (seed 0) | 1.83750000 | 1.83750000 | 4.4e-16 |
| leduc | q_learning time_average (seed 0) | 0.91648517 | 0.91648517 | 2.2e-16 |
| leduc | reinforce current (seed 0) | 1.06105100 | 1.06105100 | 8.3e-17 |
| leduc | reinforce time_average (seed 0) | 0.65992846 | 0.65992846 | 2.2e-16 |
| leduc | dqn greedy (seed 0) | 3.06250000 | 3.06250000 | 4.4e-16 |
| leduc | dqn time_average (seed 0) | 0.88209450 | 0.88209450 | 2.8e-17 |
| leduc | nfsp average_network (seed 0) | 0.36229907 | 0.36229907 | 6.9e-17 |
| leduc | nfsp greedy_best_response (seed 0) | 1.29166667 | 1.29166667 | 4.4e-16 |
