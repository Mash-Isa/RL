import numpy as np
import time
from scipy.stats import beta

from bandits import BernoulliBandit
import random
import math


class Solver(object):
    def __init__(self, bandit):
        """
        bandit (Bandit): the target bandit to solve.
        """

        np.random.seed(int(time.time()))

        self.bandit = bandit

        self.counts = [0] * self.bandit.n
        self.actions = []  # A list of machine ids, 0 to bandit.n-1.
        self.regret = 0.  # Cumulative regret.
        self.regrets = [0.]  # History of cumulative regret.

    def update_regret(self, i):
        # i (int): index of the selected machine.
        self.regret += self.bandit.best_proba - self.bandit.probas[i]
        self.regrets.append(self.regret)

    @property
    def estimated_probas(self):
        raise NotImplementedError

    def run_one_step(self):
        """Return the machine index to take action on."""
        raise NotImplementedError

    def run(self, num_steps):
        assert self.bandit is not None
        for _ in range(num_steps):
            i = self.run_one_step()

            self.counts[i] += 1
            self.actions.append(i)
            self.update_regret(i)


class EpsilonGreedy(Solver):
    def __init__(self, bandit, eps, init_proba=1.0):
        """
        eps (float): the probability to explore at each time step.
        init_proba (float): default to be 1.0; optimistic initialization
        """
        super(EpsilonGreedy, self).__init__(bandit)

        assert 0. <= eps <= 1.0
        self.eps = eps

        self.estimates = [init_proba] * self.bandit.n  # Optimistic initialization

    @property
    def estimated_probas(self):
        return self.estimates

    def run_one_step(self):

        estimates = self.estimated_probas

        if np.random.random() < self.eps: # choose the random arm with proba eps to add exploration 
            i = np.random.choice(self.bandit.n) 
        else:
            i = np.argmax(estimates)  # choose the arm with the best estimate otherwise

        reward = self.bandit.generate_reward(i)  # generate reward for choosen arm 

        self.counts[i] += 1
        self.actions.append(i)
        self.update_regret(i)

        a = 1 / self.counts[i]  
        self.estimates[i] += a * (reward - self.estimates[i]) # update the reward of choosen arm using e-greedy formula
 
        return i



class UCB1(Solver):
    def __init__(self, bandit, init_proba=1.0):
        super(UCB1, self).__init__(bandit)
        self.t = 1
        self.estimates = [init_proba] * self.bandit.n

    @property
    def estimated_probas(self):
        return self.estimates

    def run_one_step(self):

        estimates = self.estimated_probas

        n = len(self.counts)

        ucb_values = [0.0] * n
        for i in range(n): # add Ut(a) values to estimates using Hoeffding's inequality 
            if self.counts[i] == 0:
                ucb_values[i] = float('inf')
            else:
                ucb_values[i] = estimates[i] + math.sqrt((2 * math.log(self.t)) / self.counts[i])

        i = np.argmax(ucb_values) # choose the arm with the best (estimate + Ut(a))

        reward = self.bandit.generate_reward(i)

        self.counts[i] += 1
        self.actions.append(i)
        self.update_regret(i)

        a = 1 / self.counts[i]
        self.estimates[i] += a * (reward - self.estimates[i]) # update the reward of choosen arm

        self.t += 1

        return i




class BayesianUCB(Solver):
    """Assuming Beta prior."""

    def __init__(self, bandit, c=3, init_a=1, init_b=1):
        """
        c (float): how many standard dev to consider as upper confidence bound.
        init_a (int): initial value of a in Beta(a, b).
        init_b (int): initial value of b in Beta(a, b).
        """
        super(BayesianUCB, self).__init__(bandit)
        self.c = c
        self._as = [init_a] * self.bandit.n
        self._bs = [init_b] * self.bandit.n

    @property
    def estimated_probas(self):
        return [self._as[i] / float(self._as[i] + self._bs[i]) for i in range(self.bandit.n)]

    def run_one_step(self):
            n = len(self._as)

            ucb_values = [0.0] * n
            for i in range(n):
                proba = self.estimated_probas[i]
                std = math.sqrt((proba * (1 - proba)) / (self._as[i] + self._bs[i] + 1))
                ucb_values[i] = proba + self.c * std # add std of alpha and beta to estimates 

            i = np.argmax(ucb_values) # choose the arm with the best (estimates + std)

            reward = self.bandit.generate_reward(i) 

            self.counts[i] += 1
            self.actions.append(i)
            self.update_regret(i)
            # update alphas and betas
            self._as[i] += reward
            self._bs[i] += 1 - reward

            return i




class ThompsonSampling(Solver):
    def __init__(self, bandit, init_a=1, init_b=1):
        """
        init_a (int): initial value of a in Beta(a, b).
        init_b (int): initial value of b in Beta(a, b).
        """
        super(ThompsonSampling, self).__init__(bandit)

        self._as = [init_a] * self.bandit.n
        self._bs = [init_b] * self.bandit.n

    @property
    def estimated_probas(self):
        return [self._as[i] / (self._as[i] + self._bs[i]) for i in range(self.bandit.n)]

    def run_one_step(self):
        n = len(self._as)

        # samples = self.estimated_probas
        samples = [np.random.beta(self._as[i], self._bs[i]) for i in range(n)] # sample expected reward from beta distribution

        i = np.argmax(samples) # select the best action 

        reward = self.bandit.generate_reward(i)

        self.counts[i] += 1
        self.actions.append(i)
        self.update_regret(i)
        # update alphas and betas
        self._as[i] += reward
        self._bs[i] += 1 - reward

        return i


