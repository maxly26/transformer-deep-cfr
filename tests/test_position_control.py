import os
import sys

import numpy as np
import pytest
import tensorflow as tf
import pyspiel

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import models
import run
import tokenizer
from deep_cfr import DeepCFR, trim_padding


def solver(game_name, players, relative, sinusoidal):
    games = [pyspiel.load_game(f"{game_name}(players={n})") for n in players]
    return DeepCFR(games, "transformer", shared=True, relative_tokens=relative,
                   sinusoidal_positions=sinusoidal)


def states_of(game, limit):
    out, stack = [], [game.new_initial_state()]
    while stack and len(out) < limit:
        s = stack.pop()
        if s.is_terminal():
            continue
        if not s.is_chance_node():
            out.append(s)
        stack.extend(s.child(a) for a in s.legal_actions())
    return out


def test_parameter_counts_of_the_three_conditions():
    for game_name, players, a, b, c in (("kuhn_poker", [2, 3], 30658, 29634, 29730),
                                         ("leduc_poker", [2, 4], 30691, 29667, 29763)):
        counts = [solver(game_name, players, rel, sin).new_net().count_params()
                  for rel, sin in ((False, False), (False, True), (True, False))]
        assert counts == [a, b, c]
        assert a - b == tokenizer.MAX_LEN * 32


def test_sinusoidal_control_uses_the_relative_models_positions_and_no_table():
    b = solver("kuhn_poker", [2, 3], False, True).new_net()
    c = solver("kuhn_poker", [2, 3], True, False).new_net()
    assert not hasattr(b, "position_embedding") and not hasattr(b, "scalar_projection")
    for length in (1, 8, tokenizer.MAX_LEN):
        assert np.array_equal(b.position_vectors(length).numpy(), c.position_vectors(length).numpy())
        assert np.array_equal(b.position_vectors(length).numpy(),
                              models.sinusoidal_positions(tokenizer.MAX_LEN, 32)[:length])


def test_sinusoidal_control_reads_the_same_tokens_as_the_absolute_model():
    a = solver("leduc_poker", [2, 4], False, False)
    b = solver("leduc_poker", [2, 4], False, True)
    for n in (2, 3, 4):
        for s in states_of(pyspiel.load_game(f"leduc_poker(players={n})"), 300):
            assert np.array_equal(a.featurize(s, s.current_player()), b.featurize(s, s.current_player()))


def test_sinusoidal_control_input_is_positions_plus_token_embeddings():
    s = solver("kuhn_poker", [2, 3], False, True)
    net = s.new_net()
    states = states_of(pyspiel.load_game("kuhn_poker(players=4)"), 40)
    x = trim_padding(np.stack([s.featurize(st, st.current_player()) for st in states]))
    tokens = tf.constant(x, tf.int32)
    h = net.embed_tokens(tokens).numpy()
    expected = net.position_vectors(x.shape[1]).numpy()
    for i, embed in enumerate(net.field_embeddings):
        expected = expected + embed(tokens[:, :, i]).numpy()
    assert np.allclose(h, expected, atol=1e-6)


def test_sinusoidal_positions_option_is_checked_and_named():
    with pytest.raises(ValueError):
        solver("kuhn_poker", [2, 3], True, True)
    with pytest.raises(SystemExit):
        run.configure(["--tokens", "relative", "--sinusoidal-positions"])
    with pytest.raises(SystemExit):
        run.configure(["--model", "tokenmlp", "--sinusoidal-positions"])
    base = ["--game", "kuhn_poker", "--iterations", "200", "--train-steps", "1000", "--model",
            "transformer", "--lr", "0.003", "--players", "2", "3", "--eval-players", "4", "--seed", "0"]
    assert run.planned_outputs(base)[-1].endswith(
        "kuhn_poker_4p_transformer_train_steps1000_lr0.003_train2-3p_seed0.csv")
    assert run.planned_outputs(base + ["--sinusoidal-positions"])[-1].endswith(
        "kuhn_poker_4p_transformer_train_steps1000_lr0.003_sinpos_train2-3p_seed0.csv")


def test_relative_and_absolute_defaults_keep_their_old_position_layers():
    a = solver("kuhn_poker", [2, 3], False, False).new_net()
    c = solver("kuhn_poker", [2, 3], True, False).new_net()
    assert hasattr(a, "position_embedding") and not a.sinusoidal
    assert c.sinusoidal and hasattr(c, "scalar_projection") and not hasattr(c, "position_embedding")
