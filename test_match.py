from match import Match


def test_match_score():
    match = Match(rounds=2)
    assert not match.next_round()
    match.record(True, True)
    match.record(True, False)
    assert (match.player_score, match.model_score) == (1, 1)
    assert match.next_round()
    assert not match.finished()
    match.record(False, True)
    assert match.finished()
    assert not match.next_round()
    assert (match.player_score, match.model_score) == (1, 2)
