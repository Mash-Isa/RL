import numpy as np
import random

q = np.ones((3, 3))
n = np.zeros((3, 3))
e = 0.05
last = -1
loa = -1


def result(agent_action, opp_action):
    if agent_action == 0:
        return 1 if opp_action == 2 else 0 if opp_action == 0 else -1
    if agent_action == 1:
        return 1 if opp_action == 0 else 0 if opp_action == 1 else -1
    if agent_action == 2:
        return 1 if opp_action == 1 else 0 if opp_action == 2 else -1


def e_greedy(observation, configuration):
    global q, n, e, last, loa

    if last > -1:
        if loa > -1:
            n[loa][last] += 1
            q[loa][last] = (q[loa][last] * (n[loa][last] - 1) +
                            result(last, loa)) / n[loa][last]
    # print(q)
    if observation.step > 0:
        loa = observation.lastOpponentAction
        a = random.randint(0, 2)
        if random.random() > e:
            a = np.argmax(q[loa])
        last = a
        return int(a)

    return random.randint(0, 2)
