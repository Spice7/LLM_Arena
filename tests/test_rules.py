import random
import unittest
from collections import Counter

from tests.helpers import FIXED_ROLES

from llm_arena.engine import assign_roles, MatchRunner
from llm_arena.roles import Role, Winner
from llm_arena.rules import ROLE_COMPOSITION
from llm_arena.state import PlayerState
from llm_arena.win import check_winner


def players(roles, dead=()):
    return {p: PlayerState(p, r, f"a-{p}", alive=p not in dead) for p, r in roles.items()}


class RoleAssignmentTest(unittest.TestCase):
    def test_composition_is_exactly_1_1_1_2(self):
        expected = Counter({Role.MAFIA: 1, Role.POLICE: 1, Role.DOCTOR: 1, Role.CITIZEN: 2})
        self.assertEqual(Counter(ROLE_COMPOSITION), expected)
        for seed in range(200):
            roles = assign_roles(random.Random(seed))
            self.assertEqual(sorted(roles), ["P1", "P2", "P3", "P4", "P5"])
            self.assertEqual(Counter(roles.values()), expected)

    def test_assignment_varies_with_seed(self):
        mafia_seats = {next(p for p, r in assign_roles(random.Random(s)).items() if r is Role.MAFIA) for s in range(50)}
        self.assertGreater(len(mafia_seats), 1)

    def test_invalid_role_composition_rejected(self):
        from tests.helpers import make_agents

        bad = dict(FIXED_ROLES, P4=Role.MAFIA)
        with self.assertRaises(ValueError):
            MatchRunner("m", make_agents(), roles=bad)


class WinConditionTest(unittest.TestCase):
    def test_no_winner_at_start(self):
        self.assertIsNone(check_winner(players(FIXED_ROLES)))

    def test_citizen_win_when_mafia_dead(self):
        self.assertIs(check_winner(players(FIXED_ROLES, dead={"P1"})), Winner.CITIZEN_WIN)

    def test_mafia_win_when_mafia_ge_citizens(self):
        # 마피아 1 vs 시민 1
        self.assertIs(check_winner(players(FIXED_ROLES, dead={"P2", "P3", "P4"})), Winner.MAFIA_WIN)

    def test_one_mafia_vs_two_citizens_continues(self):
        self.assertIsNone(check_winner(players(FIXED_ROLES, dead={"P2", "P3"})))


if __name__ == "__main__":
    unittest.main()
