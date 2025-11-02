import numpy as np
from random import randrange


class GeneticAlgorithm:
    RANKS: np.array = np.zeros(1)
    TEAM_SIZE: int = 5
    NUM_PLAYERS: int
    NUM_TEAMS: int

    POPULATION_SIZE: int = 40

    MUTATION_RATE: float = 0.12
    STOP_POINT: float = 0.15

    def __init__(
        self,
        player_ranks: np.array,
        team_size: int = 5,
        population_size: int = 30,
        mutation_rate: float = 0.05,
    ):
        self.RANKS = player_ranks
        self.SCALED_RANKS = np.round(np.pow(self.RANKS / 5, 1.5), 2)
        print('      Ranks: ', self.RANKS)
        print('ScaledRanks: ', self.SCALED_RANKS)

        self.TEAM_SIZE = team_size
        self.NUM_PLAYERS = len(player_ranks)
        self.NUM_TEAMS = self.NUM_PLAYERS // self.TEAM_SIZE

        self.POPULATION_SIZE = population_size
        self.MUTATION_RATE = mutation_rate
        pass

    def _check_constrain(self, solution: np.array) -> bool:
        """
        The solution must not repeat a player.
        Number of unique ids should be equal to the size of the solution.
        """
        unique = np.unique(solution)
        return len(unique) == len(solution)

    def _objective_funtion(self, solution: np.array):
        """
        The goal of the algorithm should be to
        lower the difference between teams.
        Currently calculating by minimizing teams standard deviation.
        If the constrain is not met, return infinity.
        """
        if not self._check_constrain(solution):
            return np.inf
        return np.std(self._get_sums(solution))

    def split_teams(self, solution: np.array):
        return np.split(solution, self.NUM_TEAMS)

    def _get_sums(self, solution: np.array):
        """ Get sum of ranks for each team. """
        return np.sum(np.array([
            # self.RANKS[s]
            self.SCALED_RANKS[s]
            for s in self.split_teams(solution)
        ]), 1, dtype=int)

    def _inital_solution(self):
        """ Generate random inital solution """
        rnd = np.array(range(self.NUM_PLAYERS), dtype=int)
        np.random.shuffle(rnd)
        return rnd

    def _crossover(self, sol_a: np.array, sol_b: np.array):
        """
        Randomly large left subpart from parent a.
        The rest is filled in order as they appear in b.
        """
        start = randrange(0, self.NUM_PLAYERS-1)
        end = randrange(start+1, self.NUM_PLAYERS)
        rnd_a = sol_a[range(start, end)]
        child = []

        for b in sol_b:
            if b not in rnd_a:
                child.append(b)

        child = child[:start] + list(rnd_a) + child[start:]
        return np.array(child, dtype=int)

    def _mutate(self, sol: np.array):
        """ Randomly swap to random position. """
        for i in range(self.NUM_PLAYERS):
            if np.random.rand() > self.MUTATION_RATE:
                continue
            rnd = randrange(0, self.NUM_PLAYERS)
            sol[i], sol[rnd] = sol[rnd], sol[i]
        return sol

    def run(self, max_iters: int):
        """
        Runs the algorithm till reaching max_iters
        or when the solution is good enough.
        """
        
        # initalize population
        population = [
            self._inital_solution()
            for _ in range(self.POPULATION_SIZE)
        ]

        best_solution = np.array([])
        best_value = np.inf

        iter = 0  # current iteration
        while iter < max_iters:
            iter += 1

            # sort population, get top half
            Q = sorted(range(self.POPULATION_SIZE),
                       key=lambda x: self._objective_funtion(population[x]),
                       reverse=False)
            
            curr_value = self._objective_funtion(population[Q[0]])
            # print("curr_val: ", curr_value)
            if curr_value < best_value:
                best_value = curr_value
                best_solution = population[Q[0]].copy()

            # Create new population
            new_population = []
            for _ in range(self.POPULATION_SIZE):
                idx_a = randrange(0, self.POPULATION_SIZE-1)
                idx_b = randrange(0, self.POPULATION_SIZE-1)

                child = self._crossover(population[idx_a], population[idx_b])
                child = self._mutate(child)
                new_population.append(child)
            population = new_population.copy()

        return best_solution

    
