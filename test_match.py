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


def test_round_replay():
    from match import play_round
    from physics import Level, Platform

    level = Level()
    player = Platform(150, 160, -11)
    replay = play_round(level, player, lambda inputs: inputs[:, 9:10])
    assert replay.player.hit
    assert replay.model_move == Platform(150, 160, -10)
    assert replay.paths(0) == ([level.ball], [level.ball])
    assert not replay.complete(0)
    assert replay.complete(5)
    assert replay.paths(5) == (replay.player.trajectory, replay.model.trajectory)
