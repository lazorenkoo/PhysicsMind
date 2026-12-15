from dataclasses import dataclass

from physics import TIME_STEP, Platform, Result, simulate


@dataclass
class Match:
    rounds: int = 10
    current: int = 1
    player_score: int = 0
    model_score: int = 0
    scored: bool = False

    def record(self, player_hit, model_hit):
        if self.scored:
            return

        if player_hit:
            self.player_score += 1
        if model_hit:
            self.model_score += 1
        self.scored = True

    def next_round(self):
        if not self.scored or self.current >= self.rounds:
            return False

        self.current += 1
        self.scored = False
        return True

    def finished(self):
        return self.current == self.rounds and self.scored


@dataclass
class RoundReplay:
    player_move: Platform
    model_move: Platform
    player: Result
    model: Result

    def paths(self, elapsed):
        count = int(elapsed / TIME_STEP) + 1
        return self.player.trajectory[:count], self.model.trajectory[:count]

    def complete(self, elapsed):
        length = max(len(self.player.trajectory), len(self.model.trajectory))
        return elapsed >= (length - 1) * TIME_STEP


def play_round(level, player_move, model):
    from model import choose_move

    model_move = choose_move(model, level)
    player_result = simulate(level, player_move, record=True)
    model_result = simulate(level, model_move, record=True)
    return RoundReplay(player_move, model_move, player_result, model_result)
