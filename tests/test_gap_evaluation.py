from scripts.analyze_all_gap import group_regions, score_regions


def test_ground_truth_categories_partition_regions_and_partial_is_not_rescue():
    regions = [
        ({"primary_correct":True,"primary_region_errors":0},
         [{"correct":False,"region_errors":1}]),
        ({"primary_correct":False,"primary_region_errors":1},
         [{"correct":True,"region_errors":0},{"correct":False,"region_errors":1}]),
        ({"primary_correct":False,"primary_region_errors":2},
         [{"correct":False,"region_errors":1}]),
    ]
    counts=score_regions(regions)
    assert [counts[k] for k in ("primary_correct","alternative_rescue","neither_correct")]==[1,1,1]
    assert counts["rescue_fraction_when_primary_wrong"]==.5
    assert counts["correct_alternatives"]==1
    assert counts["alternative_precision"]==.25
    assert counts["neither_but_partial_improvement"]==1


def test_missing_reference_audit_cannot_be_reported_as_ground_truth():
    assert score_regions([({},[{"correct":True}])]) is None
    assert score_regions([])["alternative_precision"] is None


def test_overlapping_edits_group_once_and_runner_up_has_its_own_gap():
    class Tok:
        pieces={1:" alpha",2:" beta",3:" gamma",4:" delta",5:" extra",
                6:" other",7:" more",8:" last"}
        def decode(self,tokens):
            return "".join(self.pieces[t] for t in tokens)
    row={"id":"clip","split":"eval","corpus":"test","reference":"alpha beta gamma delta",
         "result":{"tokens":[1,2,3,4],"text":"alpha beta gamma delta",
                   "events":[{"candidate_rank":2,"gap":.06},{"candidate_rank":3,"gap":.02},
                             {"candidate_rank":2,"gap":.04},{"candidate_rank":2,"gap":.03}],
                   "alternatives":[
                       {"start":1,"end":2,"tokens":[5],"minimum_gap":.02,"source_events":[0,1]},
                       {"start":1,"end":3,"tokens":[6,7],"minimum_gap":.04,"source_events":[2]},
                       {"start":3,"end":4,"tokens":[8],"minimum_gap":.03,"source_events":[3]}]}}
    regions=group_regions(row,Tok())
    assert [(r["start"],r["end"]) for r in regions]==[(1,3),(3,4)]
    candidate=next(c for c in regions[0]["candidates"] if c["text"]==" extra gamma")
    assert candidate["minimum_gap"]==.02
    assert candidate["minimum_runner_up_gap"]==.06