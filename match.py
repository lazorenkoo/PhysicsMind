from dataclasses import dataclass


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
