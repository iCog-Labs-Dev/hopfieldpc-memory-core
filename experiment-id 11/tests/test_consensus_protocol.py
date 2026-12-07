import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from consensus_streams import stream
from consensus_study import false_vote_and_replay
from hopfield_writes import CONSENSUS_SETTINGS, selected_bank
from run_mnist import parse_args


def test_matched_histories_include_opposite_targets_and_no_data_leaks():
    for a, b in (("translation", "coordinated"), ("old_shift", "old_unrelated")):
        p, drift = stream(42, a)
        other, distractors = stream(42, b)
        assert torch.equal(p, other)
        assert all(torch.equal(x, y) for (x, _), (y, _) in zip(drift, distractors))
        assert not torch.equal(drift[-1][1], distractors[-1][1])


def test_naive_coherent_votes_from_a_single_cue_are_rejected_and_no_replay():
    d = false_vote_and_replay(42, CONSENSUS_SETTINGS)
    assert d["naive_supported"] == 8 and d["naive_accepted"]
    assert d["distinct_supported"] == 0 and d["distinct_reason"] == "support"
    assert d["replay_forecast_rms"] > 0
    assert max(t["replay_projection"] for t in d["plateau"]) > max(
        t["normal_projection"] for t in d["plateau"]
    )
    assert (
        selected_bank(
            parse_args(["--hopfield-write", "consensus_predict"])
        ).consensus.mode
        == "prediction"
    )
    assert not selected_bank(parse_args([])).global_soft_write
