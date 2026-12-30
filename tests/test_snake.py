import unittest

import numpy as np

import examples.snake.snakeGame as snakeGame
from examples.snake.trainSnakeEvoTools import (
    getAvailableSpaces,
    getFreeCases,
    getSeparatedZones,
    sort_with_index,
    trainSnakeEvo,
)


class TestSnakeFixes(unittest.TestCase):
    def test_generate_input_spatial_alignment_and_rotation_equivariance(self):
        game = snakeGame.Game(5)
        game.snake = [[0, 1], [1, 1], [2, 1], [4, 0]]  # tail=(0,1), head=(4,0)
        game.fruit = [3, 4]

        vec = trainSnakeEvo.generateInput(game.getGrid(), game.snake)
        channels = np.array(vec[: 4 * 25]).reshape(4, 5, 5)

        # All channels must use (row=y, col=x)
        self.assertEqual(channels[0, 0, 4], 1)  # head at (x=4, y=0)
        self.assertEqual(channels[0, 4, 0], 0)  # NOT transposed
        self.assertEqual(channels[1, 4, 3], 1)  # fruit at (x=3, y=4)
        self.assertEqual(channels[2, 0, 4], 1)  # body includes head at (x=4, y=0)
        self.assertEqual(channels[2, 1, 0], 1)  # body includes tail at (x=0, y=1)
        self.assertEqual(channels[3, 1, 0], 1)  # tail at (x=0, y=1)
        self.assertEqual(channels[3, 0, 1], 0)  # NOT transposed

        # Rotating the game by 90 deg must rotate all 4 channels by the same np.rot90
        rotated = trainSnakeEvo.rotateGame(game.snake, game.fruit, 5)
        for k in range(4):
            rg = snakeGame.Game(5)
            rg.snake, rg.fruit = rotated[k]
            rvec = trainSnakeEvo.generateInput(rg.getGrid(), rg.snake)
            rchannels = np.array(rvec[: 4 * 25]).reshape(4, 5, 5)
            expected = np.rot90(channels, k=k, axes=(1, 2))
            np.testing.assert_array_equal(rchannels, expected)

    def test_get_free_cases_detects_tail_reachability(self):
        # Snake coiled in top-left; tail=[0,0], head=[0,1]
        snake = [[0, 0], [1, 0], [1, 1], [0, 1]]
        spaces = getAvailableSpaces(snake, snake[-1], 5)
        # UP -> [0,0] is the tail itself: directly reachable
        self.assertTrue(spaces[0][1])
        self.assertEqual(len(spaces[0][0]), 1)
        # DOWN -> [0,2] opens to the rest of the 5x5 board (21 empty cells),
        # but [0,0] is walled off by [1,0] and [0,1], so tail is not reachable there
        self.assertEqual(len(spaces[1][0]), 21)
        self.assertFalse(spaces[1][1])
        # LEFT -> out of bounds, RIGHT -> body [1,1]
        self.assertEqual(spaces[2], ([], False))
        self.assertEqual(spaces[3], ([], False))

        # Open board where empty cells touch the tail [0,2]
        snake2 = [[0, 2], [1, 2], [2, 2], [3, 2]]
        cells, can_reach_tail = getFreeCases(snake2, [], [3, 1], 5)
        self.assertEqual(len(cells), 21)
        self.assertTrue(can_reach_tail)

    def test_get_separated_zones(self):
        # Horizontal wall splitting 5x5 into top (2 rows) and bottom (2 rows)
        wall_snake = [[0, 2], [1, 2], [2, 2], [3, 2], [4, 2]]
        self.assertEqual(getSeparatedZones(wall_snake, 5), 2)

        # Open board with a 4-cell snake not reaching the right edge -> 1 zone
        open_snake = [[0, 2], [1, 2], [2, 2], [3, 2]]
        self.assertEqual(getSeparatedZones(open_snake, 5), 1)

    def test_sort_with_index_descending(self):
        sorted_res = sort_with_index([-1.0, 0.2, 0.9, -1.0])
        self.assertEqual(sorted_res[0], [0.9, 2])
        self.assertEqual(sorted_res[1], [0.2, 1])

    def test_supervise_answer_breaks_loop_at_most_uncertain_step(self):
        # Loop between S_a and S_b:
        # At S_a (step 1), agent hesitated strongly: [0.51, 0.49, -1, -1] (diff=0.02)
        # At S_b (step 2), agent was confident:      [0.95, 0.05, -1, -1] (diff=0.90)
        s_a = [[0, 0], [1, 0], [1, 1], [0, 1]]
        s_b = [[1, 0], [1, 1], [0, 1], [0, 2]]
        previous_data = [
            {"snake": s_a, "index": 3, "result": [0.9, 0.1, -1, -1]},   # entered s_a
            {"snake": s_b, "index": 1, "result": [0.51, 0.49, -1, -1]}, # from s_a chose 1 (hesitant)
            {"snake": s_a, "index": 0, "result": [0.95, 0.05, -1, -1]}, # from s_b chose 0 (confident)
        ]
        # Back at s_a: since step 1 (from s_a) has the smallest margin (0.02 < 0.90),
        # its chosen action (index=1) should be marked -0.5
        res = trainSnakeEvo.superviseAnswer(5, s_a, [0.51, 0.49, 0.8, 0.8], previous_data)
        self.assertEqual(res[1], -0.5)
        # Illegal moves remain -1 (never overwritten)
        self.assertEqual(res[2], -1)
        self.assertEqual(res[3], -1)


if __name__ == "__main__":
    unittest.main()
