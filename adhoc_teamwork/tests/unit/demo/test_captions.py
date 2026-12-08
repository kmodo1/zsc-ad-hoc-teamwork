"""Unit tests for demo/captions.py.

Usage:
    pytest adhoc_teamwork/tests/unit/demo/test_captions.py
"""

from adhoc_teamwork.demo import captions
from adhoc_teamwork.tests.unit.demo.sample import FIXED_REFERENCE, VERSUS_REFERENCE, make_recording

SPREAD = [0.4, 0.3, 0.3]
NAMES = ["hsp1", "hsp2", "hsp3"]


def _locked(**kwargs):
    """Member hsp1 holds most of the weight throughout."""
    return make_recording(weights=[0.8, 0.2], steps=300, **kwargs)


def _blending(**kwargs):
    return make_recording(weights=SPREAD, steps=300, names=NAMES, **kwargs)


# --- headings --------------------------------------------------------------------


def test_the_other_team_is_named_in_titles():
    assert captions.versus_name(make_recording()[0]) == "fixed equal weights"
    assert captions.versus_name(make_recording(versus="fcp_s36_3")[0]) == "FCP seed 3"


def test_the_best_existing_agent_is_labeled_as_such():
    meta, _ = make_recording(versus="fcp_s36_3", reference=VERSUS_REFERENCE)
    assert captions.versus_is_best_existing(meta)
    assert captions.right_label(meta) == "FCP seed 3: best existing agent with this partner"


def test_another_existing_agent_is_not():
    meta, _ = make_recording(
        versus="fcp_s36_3", reference={**VERSUS_REFERENCE, "pair_best_agent": ["MEP seed 1", 160.0]}
    )
    assert captions.right_label(meta) == "FCP seed 3, an existing ZSC agent"


# --- captions over the episode ---------------------------------------------------


def test_a_locked_episode_first_tells_how_the_weights_settled():
    assert "By step 0 the network puts 80% on hsp1" in captions.caption(*_locked(), t=5)


def test_then_that_they_stay_and_how_specific_the_choice_is():
    text = captions.caption(*_locked(reference=FIXED_REFERENCE, average_weights=[0.3, 0.7]), t=50)
    assert "the member that does best with this partner on its own" in text
    assert "it gives hsp1 only 30%" in text


def test_then_what_equal_weights_would_have_scored():
    text = captions.caption(*_locked(reference=FIXED_REFERENCE), t=250)
    assert "that mix scores 90 with this partner, hsp1 alone 205, and ours 210" in text


def test_without_a_reference_it_ends_on_the_scores_so_far():
    assert captions.caption(*_locked(), t=250).startswith("So far: ours")


def test_a_blending_episode_starts_from_the_mix():
    assert "Ours mixes 3 specialists with learned weights." in captions.caption(*_blending(), t=0)


def test_then_describes_the_blend():
    text = captions.caption(*_blending(), t=100)
    assert "the largest is 40% right now" in text and "on 0 of 101 steps" in text


def test_then_ends_on_the_scores_so_far():
    text = captions.caption(*_blending(reference=FIXED_REFERENCE), t=290)
    assert "Over the full evaluation with this partner and seat: ours 210, fixed weights 90." in text


# --- cards -----------------------------------------------------------------------


def test_the_title_card_describes_both_teams():
    text = " ".join(line for line, _ in captions.intro_lines(make_recording()[0]))
    assert "2 frozen specialists" in text and "the same 2 specialists with fixed equal weights" in text
    text = " ".join(
        line for line, _ in captions.intro_lines(make_recording(versus="fcp_s36_3", reference=VERSUS_REFERENCE)[0])
    )
    assert "best of 35 agents" in text


def test_context_is_what_else_was_measured_with_this_partner():
    text = captions.context_text(make_recording(reference=FIXED_REFERENCE)[0])
    assert "hsp1 alone 205.0" in text and "held fixed, 100.0" in text and "(MEP) 220.0" in text
    assert captions.context_text(make_recording()[0]) is None


def test_context_does_not_repeat_the_comparison_agents_method():
    reference = {**VERSUS_REFERENCE, "pair_best_baseline": ["FCP", 140.0]}
    text = captions.context_text(make_recording(versus="fcp_s36_3", reference=reference)[0])
    assert "best existing method" not in text and "FCP, mean of its trained agents, 140.0" in text


def test_choosing_is_explained_when_the_best_member_was_chosen():
    text = captions.why_text(*_locked(reference=FIXED_REFERENCE))
    assert text.startswith("Why: after 0 steps the network puts most of the weight on hsp1")
    assert "the choice has to be made for this partner" in text


def test_choosing_another_member_is_not_explained_away():
    reference = {**FIXED_REFERENCE, "pair_best_member": ["hsp2", 205.0]}
    assert captions.why_text(*_locked(reference=reference)) is None


def test_blending_is_explained_with_the_size_of_the_gain():
    def why(adaptive):
        return captions.why_text(
            *_blending(reference={**VERSUS_REFERENCE, "pair_adaptive": adaptive}, versus="fcp_s36_3")
        )

    assert "doesn't help with this partner" in why(80.0)
    assert "adds little here (+5 over" in why(95.0)
    assert "adds +110 over fixed equal weights" in why(200.0)


def test_beating_every_existing_agent_is_only_claimed_when_true():
    beats = captions.why_text(*_blending(reference=VERSUS_REFERENCE, versus="fcp_s36_3"))
    trails = captions.why_text(*_blending(reference={**VERSUS_REFERENCE, "pair_adaptive": 120.0}, versus="fcp_s36_3"))
    assert "above every single existing agent" in beats and "above every single" not in trails


def test_the_note_admits_the_partner_was_selected():
    assert "gain over fixed weights is +37 points" in captions.selection_note(
        make_recording(reference=FIXED_REFERENCE)[0]
    )
    versus = captions.selection_note(make_recording(versus="fcp_s36_3", reference=VERSUS_REFERENCE)[0])
    assert "ours 273.0, FCP seed 3 300.0" in versus
    assert captions.selection_note(make_recording()[0]) is None
