from genetic_algorithm import GeneticAlgorithm
import numpy as np


def main():
    players = [
        27, 27, 21, 23, 25, 19,  # 10d4
        31, 33, 34, 28, 27, 24,  # 3d8+16
        24, 24, 22, 29, 21, 22,  # 1d12+1d6+16
        27, 33, 30, 27, 19, 33,  # 1d6*3+1d6+12
    ]
    players = np.array(players)

    genetic_alg = GeneticAlgorithm(
        player_ranks=players,
        team_size=4,
    )

    solution = genetic_alg.run(310)
    teams = genetic_alg.split_teams(solution)
    team_sums = genetic_alg._get_sums(solution)
    print(f"players: {players}")
    print(f"sorted players: {sorted(map(int, players), reverse=False)}")
    print(f"solution: {solution}")
    print(f"obj_value: {genetic_alg._objective_funtion(solution)}")

    print()
    print("teams:")
    i = 0
    for team, tsum in zip(teams, team_sums):
        i += 1
        print(f'{i}: {team} [{players[team]}]', end='\t')
        print(f'approx val: {tsum}')


if __name__ == '__main__':
    main()
