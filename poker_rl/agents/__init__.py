from poker_rl.agents.baselines import always_bet_policy, random_policy
from poker_rl.agents.dqn import DQN
from poker_rl.agents.nfsp import NFSP
from poker_rl.agents.reinforce import Reinforce
from poker_rl.agents.tabular_q import TabularQ

LEARNERS = {"q_learning": TabularQ, "reinforce": Reinforce, "dqn": DQN, "nfsp": NFSP}
