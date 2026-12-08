"""A small hand-made recording, shared by the demo tests.

Usage:
    from adhoc_teamwork.tests.unit.demo.sample import make_recording
    meta, teams = make_recording(weights=[0.8, 0.2])
"""


def make_frame(score=0.0, weights=None, ego_action=4, top_action=4, prev=None, objects=()):
    """One step; by default both agents stand still on an empty kitchen's floor."""
    return {
        "players": [[1, 1, 0, ""], [2, 1, 1, "o"]],
        "objects": [list(o) for o in objects],
        "score": score,
        "prev_partner_action": prev,
        "ego_action": ego_action,
        "top_action": top_action if weights is not None else None,
        "weights": weights,
    }


def make_recording(weights=(0.5, 0.5), steps=30, scores=(40.0, 20.0), versus="fixed", reference=None, **meta):
    """(meta, teams) of an episode whose weights never change."""
    ours = [make_frame(weights=list(weights), prev=None if t == 0 else 1) for t in range(steps)]
    ours.append(make_frame(score=scores[0]))
    other = [make_frame() for _ in range(steps)] + [make_frame(score=scores[1])]
    description = {
        "layout": "unident_s",
        "population": "hsp-w1",
        "partner": "bias6_mid",
        "position": 1,
        "seed": 0,
        "action_rule": "argmax",
        "checkpoint": "/scratch/runs/unident_s/hsp-w1/arm/seed0/ensemble.pt",
        "names": ["hsp1", "hsp2"],
        "terrain": ["XXPXX", "X   X", "XODSX"],
        "cook_time": 20,
        "soup_size": 3,
        "horizon": steps,
        "reference": reference,
        "average_weights": None,
        "member_kind": "specialists",
        "versus": versus,
        "other_label": "same 2 specialists, fixed equal weights"
        if versus == "fixed"
        else "FCP seed 3, an existing ZSC agent",
        "other_short": "fixed weights" if versus == "fixed" else "FCP seed 3",
        "versus_is_member": False,
    }
    description.update(meta)
    return description, {"adaptive": ours, "other": other}


FIXED_REFERENCE = {
    "runs": 5,
    "n_partners": 10,
    "pair_fixed": 90.0,
    "pair_adaptive": 210.0,
    "all_fixed": 236.0,
    "all_adaptive": 273.0,
    "pair_learned_static": 100.0,
    "pair_best_member": ["hsp1", 205.0],
    "pair_best_baseline": ["MEP", 220.0],
}
VERSUS_REFERENCE = {
    **FIXED_REFERENCE,
    "pair_versus": 157.0,
    "all_versus": 300.0,
    "pair_versus_family": ["FCP", 140.0],
    "pair_best_agent": ["FCP seed 3", 157.0],
    "n_existing_agents": 35,
}
