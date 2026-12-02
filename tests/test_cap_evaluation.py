from scripts.analyze_branch_caps import alternative_selected
from scripts.analyze_capped_pilot import possible_reference_boundaries


def test_cap_and_gap_must_be_satisfied_by_the_same_source_event():
    events=[{"candidate_rank":2,"gap":.2}, {"candidate_rank":5,"gap":.01}]
    alt={"source_events":[0,1]}
    assert not alternative_selected(alt,events,.1,2)
    assert alternative_selected(alt,events,.3,2)
    assert alternative_selected(alt,events,.1,4)


def test_unique_reference_boundary_and_deletion_ambiguity():
    assert possible_reference_boundaries("a good day".split(),"a bad day".split(),[1,2]) == [[1],[2]]
    assert possible_reference_boundaries("a very good day".split(),"a good day".split(),[1,2]) == [[1,2],[3]]

def test_deletion_boundary_ambiguity_is_not_forced_into_a_gt_hit():
    from scripts.analyze_branch_caps import summarize
    row={"id":"x","baseline":{"errors":1},"result":{
        "events":[{"gap":.01,"candidate_rank":2,"extra_decoder_rows":1}],
        "alternatives":[{"start":0,"end":1,"source_events":[0],"single_edit_errors":0}],
        "words":[{"start":0,"end":1}]}}
    region={"id":"x","region_id":"x:0:1","original_normalized":"new",
            "possible_targets":[{"text":"new"},{"text":"sort of new"}],
            "candidates":[{"normalized":"sort of new","alternative_indices":[0]}]}
    result=summarize([row],[region],.1,2)
    assert result["ground_truth"] is None
    assert result["alignment_robust_counts"]["ambiguous"]==1
    assert result["rescue_bounds"]==[0,1]
    assert result["best_one_edit_per_clip_oracle_errors"]==0
    assert result["single_edit_effects"]=={"improve":1,"same":0,"worsen":0}