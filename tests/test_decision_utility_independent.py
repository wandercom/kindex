from __future__ import annotations

import copy
import hashlib
import json

import pytest
from pydantic import ValidationError

from kindex.config import Config
from kindex.recall_cues import source_fingerprint
from kindex.store import Store
from kindex.retrieve import format_context_block
from kindex.decision_utility import (
    DecisionUtilityCandidate,
    DecisionUtilityFeedback,
    DecisionUtilityRequest,
    shadow_decision_utility,
)

CUT = "2026-01-02T00:00:00Z"
PRE = "2026-01-01T20:00:00Z"
POST = "2026-01-02T01:00:00Z"
EVAL = "2026-01-03T00:00:00Z"
SNAP = "2026-01-02T00:30:00Z"
HELD = "held-case"
ZERO_IGNORED = dict(trace=0,scope=0,noncandidate=0,stale_version=0,other_episode=0)
FINGER = "a" * 64


def candidate(node_id="a", rank=1, relevance=.5, fingerprint=FINGER):
    return dict(node_id=node_id, source_sha256=fingerprint,
                baseline_rank=rank, relevance=relevance)


def feedback(node="a", event="e1", episode="p1", verdict="useful",
             at=PRE, source="human", **kwargs):
    return dict(event_id=event, episode_id=episode, context="payment",
                graph_id="g", node_id=node, source_sha256=FINGER,
                observed_at=at, verdict=verdict, source=source) | kwargs


def request(candidates=None, training=None, holdout=None, **kwargs):
    c = [candidate()] if candidates is None else candidates
    k = kwargs.get("top_k", 3)
    baseline = [row["node_id"] for row in sorted(c,key=lambda row: int(row["baseline_rank"]))[:k]] if isinstance(k,int) and k>=0 else []
    return dict(graph_id="g", context="payment", candidates=c,
                training=[] if training is None else training,
                holdout=[] if holdout is None else holdout,
                cutoff_at=CUT, evaluation_at=EVAL, top_k=3,
                snapshot_at=SNAP,snapshot_sha256="9"*64,heldout_episode_id=HELD,
                baseline_ids=baseline,protected_ids=[]) | kwargs


def evaluate(**kwargs):
    return shadow_decision_utility(DecisionUtilityRequest(**request(**kwargs)))


def rows(result):
    return {row["node_id"]: row for row in result["candidates"]}


def rejects(payload):
    with pytest.raises((ValidationError, ValueError)):
        shadow_decision_utility(DecisionUtilityRequest(**payload))


def episode_series(node, verdict, n, prefix, at=PRE):
    return [feedback(node, prefix+str(i), prefix+str(i), verdict, at)
            for i in range(n)]


def test_closed_strict_models_and_scope_validation():
    assert DecisionUtilityCandidate(**candidate()).node_id == "a"
    assert DecisionUtilityFeedback(**feedback()).source == "human"
    for payload in (
        request(candidates=[]), request(candidates=[candidate()]*257),
        request(candidates=[candidate(), candidate("a", 2)]),
        request(candidates=[candidate(), candidate("b", 1)]),
        request(candidates=[candidate(rank=0)]), request(candidates=[candidate(rank=True)]),
        request(candidates=[candidate(rank="1")]),
        request(candidates=[candidate(relevance=True)]),
        request(candidates=[candidate(relevance=float("nan"))]),
        request(candidates=[candidate(relevance=float("inf"))]),
        request(candidates=[candidate(relevance=-.1)]),
        request(candidates=[candidate(relevance=1.01)]),
        request(candidates=[candidate(fingerprint="A"*64)]),
        request(candidates=[candidate(fingerprint="a"*63)]),
        request(candidates=[candidate(node_id="")]),
        request(candidates=[candidate(node_id="a"*257)]),
        request(candidates=[candidate() | {"extra": True}]),
        request(training=[feedback() | {"extra": True}]),
        request(training=[feedback(source="inferred")]),
        request(training=[feedback(verdict="unknown")]),
        request(training=[feedback(event="")]),
        request(training=[feedback(episode="")]),
        request(graph_id=""), request(context="x"*257),
        request(top_k=0), request(top_k=21), request(top_k=True),
        request(top_k="3"), request(extra=True),
        request(training=[feedback()]*4097),
        request(holdout=[feedback(at=POST)]*4097),
    ):
        rejects(payload)
    with pytest.raises((TypeError, ValueError)):
        shadow_decision_utility(request())


def test_chronology_strict_even_excluded_events_and_episode_leakage():
    for bad in (
        request(cutoff_at=EVAL),
        request(cutoff_at="2026-01-02T00:00:00"),
        request(cutoff_at="2026-01-02"),
        request(training=[feedback(at=POST)]),
        request(training=[feedback(at="2026-01-01T20:00:00")]),
        request(holdout=[feedback(at=CUT,episode=HELD)]),
        request(holdout=[feedback(at="2026-01-03T00:00:01Z",episode=HELD)]),
        request(training=[feedback(episode=HELD)], holdout=[feedback(event="different", episode=HELD, at=POST)]),
        request(training=[feedback(episode=HELD)],holdout=[]),
    ):
        rejects(bad)
    r=evaluate(training=[feedback(at=CUT)],
               holdout=[feedback(event="e2", episode=HELD, at=EVAL)])
    assert rows(r)["a"]["positive"] == 1
    assert r["proposed_metrics"]["judged"] == 1


def test_exact_duplicate_event_and_same_episode_dedup_conflict():
    e=feedback()
    r=evaluate(training=[e, copy.deepcopy(e), e | {"event_id":"other"}])
    assert rows(r)["a"]["positive"] == 1
    for data in (
        request(training=[e, e | {"verdict":"not_useful"}]),
        request(training=[e, e | {"event_id":"different","verdict":"not_useful"}]),
        request(training=[e | {"event_id":"different","verdict":"not_useful"}, e]),
        request(training=[e],holdout=[e | {"episode_id":HELD,"observed_at":POST}]),
    ):
        rejects(data)
    r=evaluate(training=[e, e | {"event_id":"trace","source":"trace","verdict":"not_useful"}])
    assert rows(r)["a"]["positive"]==1 and rows(r)["a"]["negative"]==0
    assert r["training_ignored"]==ZERO_IGNORED|{"trace":1}


def test_unknown_neutral_laplace_training_and_no_unrelated_filler():
    candidates=[candidate("positive",3,.8), candidate("negative",2,.8),
                candidate("unknown",1,.8), candidate("zero",4,0.0)]
    training=episode_series("positive","useful",3,"p")+episode_series("negative","not_useful",3,"n")+episode_series("unknown","not_useful",2,"u")
    r=evaluate(candidates=candidates,training=training,top_k=4)
    assert set(r)=={"mode","graph_id","context","top_k","training_ignored","holdout_ignored",
                   "candidates","baseline_ids","proposed_ids","baseline_metrics","proposed_metrics","snapshot_at","snapshot_sha256","heldout_episode_id","eligible_total","candidate_count","window_coverage","relevance_ids","relevance_metrics","judged_candidate_count","useful_candidate_count","ambiguous_candidate_count","unobserved_candidate_count","baseline_kind","cutoff_at","evaluation_at","request_sha256","protected_outside_window_count","baseline_outside_window_count","protected_total","protected_candidate_count"}
    assert (r["mode"],r["graph_id"],r["context"],r["top_k"])==("shadow-only","g","payment",4)
    assert r["baseline_ids"]==["unknown","negative","positive","zero"]
    assert r["proposed_ids"]==["positive","unknown","negative"]
    assert [row["node_id"] for row in r["candidates"]]==sorted(["positive","negative","unknown","zero"])
    rr=rows(r)
    assert rr["positive"]==dict(node_id="positive",source_sha256=FINGER,baseline_rank=3,relevance=.8,
                                positive=3,negative=0,utility=.8,score=pytest.approx(.92),state="estimated")
    assert rr["negative"]["utility"]==pytest.approx(.2)
    assert rr["negative"]["score"]==pytest.approx(.68)
    assert rr["unknown"]["utility"] is None and rr["unknown"]["score"]==.8 and rr["unknown"]["state"]=="unknown"
    assert rr["unknown"]["negative"]==2
    assert rr["zero"]["score"]==0.0
    assert r["proposed_metrics"]==dict(selected=3,judged=0,useful=0,not_useful=0,unjudged=3,useful_recall=None,protected_selected=0,protected_recall=None,ambiguous=0,unobserved=3)


def test_foreign_stale_non_candidate_trace_are_ignored_not_negative():
    bad=[
        feedback(event="wrong-g",episode="g",graph_id="other",verdict="not_useful"),
        feedback(event="wrong-c",episode="c",context="other",verdict="not_useful"),
        feedback(event="wrong-v",episode="v",source_sha256="e"*64,verdict="not_useful"),
        feedback(node="absent",event="absent",episode="absent",verdict="not_useful"),
        feedback(event="trace",episode="trace",source="trace",verdict="not_useful"),
    ]
    training=bad+[copy.deepcopy(bad[0]),feedback(event="real",episode="real")]
    held=[e | {"event_id":"held-"+e["event_id"],"episode_id":HELD,
               "observed_at":POST} for e in bad]
    r=evaluate(training=training,holdout=held)
    assert r["training_ignored"]==r["holdout_ignored"]==dict(trace=1,scope=2,noncandidate=1,stale_version=1,other_episode=0)
    assert rows(r)["a"]["positive"]==1 and rows(r)["a"]["negative"]==0
    assert r["proposed_metrics"]["unjudged"]==1


def test_holdout_metrics_ambiguity_and_no_holdout_training_leakage():
    c=[candidate("good",3,.9),candidate("bad",2,.5),candidate("unknown",1,.2),candidate("ambig",4,.4)]
    held=[feedback("good","e1",HELD,"useful",POST),
          feedback("bad","e2",HELD,"not_useful",POST),
          feedback("ambig","e3",HELD,"useful",POST),
          feedback("ambig","e4",HELD,"not_useful",POST),
          feedback("good","e5",HELD,"useful",POST)]
    r=evaluate(candidates=c,holdout=held,top_k=2)
    assert r["baseline_ids"]==["unknown","bad"]
    assert r["proposed_ids"]==["good","bad"]
    assert r["baseline_metrics"]==dict(selected=2,judged=1,useful=0,not_useful=1,unjudged=1,useful_recall=0.0,protected_selected=0,protected_recall=None,ambiguous=0,unobserved=1)
    assert r["proposed_metrics"]==dict(selected=2,judged=2,useful=1,not_useful=1,unjudged=0,useful_recall=1.0,protected_selected=0,protected_recall=None,ambiguous=0,unobserved=0)
    all_r=evaluate(candidates=c,holdout=held,top_k=4)
    assert (all_r["judged_candidate_count"],all_r["useful_candidate_count"],all_r["ambiguous_candidate_count"],all_r["unobserved_candidate_count"])==(2,1,1,1)
    assert all_r["proposed_metrics"]==dict(selected=4,judged=2,useful=1,not_useful=1,unjudged=2,useful_recall=1.0,protected_selected=0,protected_recall=None,ambiguous=1,unobserved=1)
    flipped=[e|{"verdict":"not_useful" if e["verdict"]=="useful" else "useful"} for e in held]
    opposite=evaluate(candidates=c,holdout=flipped,top_k=2)
    for field in ("candidates","baseline_ids","proposed_ids"):
        assert opposite[field]==r[field]


def test_exact_rank_tiebreak_and_order_invariance():
    c=[candidate("z",1,.7),candidate("a",2,.7),candidate("m",3,.7)]
    tr=episode_series("a","useful",2,"p")
    h=[feedback("a","held",HELD,"useful",POST)]
    r=evaluate(candidates=c,training=tr,holdout=h)
    assert r["proposed_ids"]==["z","a","m"]
    reordered=evaluate(candidates=list(reversed(c)),training=list(reversed(tr)),holdout=h)
    assert {k:v for k,v in r.items() if k!="request_sha256"}=={k:v for k,v in reordered.items() if k!="request_sha256"}
    assert r["request_sha256"]!=reordered["request_sha256"]
    assert r==evaluate(candidates=c,training=tr,holdout=h)


def test_real_disposable_graph_readonly_snapshot_preserves_binding_and_valuable_log(tmp_path,monkeypatch):
    for key in ("KIN_PROFILE","KIN_PROJECT","KIN_PROJECT_PATH"):
        monkeypatch.delenv(key,raising=False)
    monkeypatch.chdir(tmp_path)
    store=Store(Config(data_dir=str(tmp_path/"fixture-data")))
    try:
        store.add_node("Synthetic settlement invariant",node_id="binding",node_type="decision",
                       content="Retries retain the same settlement operation identifier",weight=.25,queue_embedding=False)
        for i in range(7):
            store.add_node("Synthetic factory run verdict "+str(i),node_id="routine"+str(i),
                           node_type="decision",content="Routine fixture output",weight=.9,queue_embedding=False)
        store.add_node("Synthetic run proof",node_id="valuable-log",node_type="decision",
                       content="Settlement operation identifier survives retry, verified evidence",weight=.2,queue_embedding=False)
        anchor=store.add_node("Settlement retry context",node_id="anchor",content="Synthetic settlement retry",queue_embedding=False)
        baseline=store.all_nodes(node_type="decision",status="active",limit=20)
        matches={n["id"] for n in store.fts_search("settlement operation identifier",limit=20) if n["type"]=="decision"}
        assert matches=={"binding","valuable-log"}
        assert all(n["id"].startswith("routine") for n in baseline[:5])
        formatted=format_context_block(store,[store.peek_node(anchor)],query="settlement operation identifier",level="abridged")
        section=formatted.split("### Recent decisions")[1].split("###")[0]
        assert "Synthetic settlement invariant" not in section and "Synthetic run proof" not in section
        before={n["id"]:source_fingerprint(store.peek_node(n["id"])) for n in baseline}
        c=[candidate(n["id"],i+1,.8 if n["id"] in matches else 0.0,before[n["id"]]) for i,n in enumerate(baseline)]
        tr=[e|{"source_sha256":before["valuable-log"]} for e in episode_series("valuable-log","useful",3,"log")]
        h=[feedback("binding","hb",HELD,"useful",POST,source_sha256=before["binding"]),
           feedback("valuable-log","hl",HELD,"useful",POST,source_sha256=before["valuable-log"])]
        r=evaluate(candidates=c,training=tr,holdout=h,top_k=3)
        assert r["proposed_ids"]==["valuable-log","binding"]
        assert r["baseline_metrics"]["useful_recall"]==0.0
        assert r["proposed_metrics"]["useful_recall"]==1.0
        assert before=={n["id"]:source_fingerprint(store.peek_node(n["id"])) for n in baseline}
        assert not any("Synthetic" in str(x) for x in r["candidates"])
    finally:
        store.close()


def test_three_arms_protected_evaluation_and_candidate_window_coverage():
    c=[candidate("binding",4,.75),candidate("routine",1,0.0),
       candidate("log",3,.8),candidate("other",2,.7)]
    tr=episode_series("binding","not_useful",3,"binding")+episode_series("other","useful",3,"other")
    h=[feedback("binding","h-b",HELD,"useful",POST),feedback("log","h-l",HELD,"useful",POST),
       feedback("other","h-o",HELD,"not_useful",POST)]
    r=evaluate(candidates=c,training=tr,holdout=h,top_k=2,baseline_ids=["routine"],
               protected_ids=["binding","log"],eligible_total=8)
    assert r["baseline_ids"]==["routine"]
    assert r["relevance_ids"]==["log","binding"]
    assert r["proposed_ids"]==["other","log"]
    assert r["relevance_metrics"]["protected_recall"]==1.0
    assert (r["relevance_metrics"]["useful"],r["relevance_metrics"]["not_useful"],r["relevance_metrics"]["useful_recall"])==(2,0,1.0)
    assert (r["proposed_metrics"]["useful"],r["proposed_metrics"]["not_useful"],r["proposed_metrics"]["useful_recall"])==(1,1,.5)
    assert r["proposed_metrics"]["protected_recall"]==.5
    assert r["baseline_metrics"]["protected_recall"]==0.0
    assert r["eligible_total"]==8 and r["candidate_count"]==4 and r["window_coverage"]==.5
    no_protect=evaluate(candidates=c,training=tr,holdout=h,top_k=2,baseline_ids=["routine"])
    assert no_protect["window_coverage"] is None and no_protect["eligible_total"] is None
    assert (r["judged_candidate_count"],r["useful_candidate_count"],r["ambiguous_candidate_count"],r["unobserved_candidate_count"])==(3,2,0,1)
    for key in ("baseline_ids","proposed_ids","relevance_ids","candidates"):
        assert r[key]==no_protect[key]


def test_amended_identity_snapshot_and_bounds_fail_closed_even_construct_bypass():
    for changes in (
        {"snapshot_at":"2026-01-01T00:00:00Z"}, {"snapshot_at":EVAL},
        {"snapshot_sha256":"A"*64},{"heldout_episode_id":" "},
        {"baseline_ids":["a","a"]},
        {"baseline_ids":["a"],"top_k":0},
        {"protected_ids":["a","a"]},{"eligible_total":0},{"eligible_total":True},
        {"context":"customer secret string"},{"graph_id":"é"},
        {"candidates":[candidate(node_id="a b")]},
        {"training":[feedback(event=" space")]},
    ):
        rejects(request(**changes))
    invalid=DecisionUtilityRequest.model_construct(**request(context="private secret label"))
    with pytest.raises((ValidationError,ValueError)) as exc:
        shadow_decision_utility(invalid)
    assert "private secret label" not in str(exc.value)
    valid=DecisionUtilityRequest(**request())
    object.__setattr__(valid,"top_k",False)
    with pytest.raises((ValidationError,ValueError)):
        shadow_decision_utility(valid)
    r=evaluate(baseline_ids=[])
    assert r["baseline_ids"]==[] and r["baseline_metrics"]["selected"]==0


def test_ignored_priority_before_chronology_and_canonical_timestamp_dedup():
    a=feedback(event="trace",episode=HELD,source="trace",at=POST,graph_id="foreign")
    b=feedback(event="scope",episode=HELD,at=POST,graph_id="foreign",node="missing")
    c=feedback(event="missing",episode=HELD,at=POST,node="missing",source_sha256="d"*64)
    d=feedback(event="stale",episode=HELD,at=POST,source_sha256="d"*64)
    h=feedback(event="different",episode="other-case",at=PRE)
    x=feedback(event="canonical",episode="training",at="2026-01-01T20:00:00Z")
    y=x|{"observed_at":"2026-01-01T15:00:00-05:00"}
    r=evaluate(training=[a,b,c,d,x,y],holdout=[h])
    assert r["training_ignored"]==dict(trace=1,scope=1,noncandidate=1,stale_version=1,other_episode=0)
    assert r["holdout_ignored"]==ZERO_IGNORED|{"other_episode":1}
    assert rows(r)["a"]["positive"]==1
    # Cross-arm duplicate event ID still refuses, irrespective of eligibility.
    rejects(request(training=[a],holdout=[a]))
    # Exact same case judgement before snapshot cannot score.
    rejects(request(holdout=[feedback(event="pre-snapshot",episode=HELD,at="2026-01-02T00:15:00Z")]))


def test_protected_denominator_counts_relevant_missed_candidates_and_actual_formatter_outputs():
    c=[candidate("binding-in",2,.8),candidate("ordinary",1,.9)]
    r=evaluate(candidates=c,top_k=3,baseline_kind="abridged",
               baseline_ids=["outside-binding","ordinary","outside-other"],
               protected_ids=["binding-in","outside-binding","outside-second"],
               eligible_total=5,
               holdout=[feedback("binding-in","h-in",HELD,"useful",POST),
                        feedback("outside-binding","h-out",HELD,"useful",POST)])
    assert r["baseline_ids"]==["outside-binding","ordinary","outside-other"]
    assert r["relevance_ids"]==r["proposed_ids"]==["ordinary","binding-in"]
    assert r["protected_outside_window_count"]==2
    assert r["baseline_outside_window_count"]==2
    assert r["protected_total"]==3 and r["protected_candidate_count"]==1
    assert r["baseline_metrics"]["protected_recall"]==pytest.approx(1/3)
    assert r["proposed_metrics"]["protected_recall"]==pytest.approx(1/3)
    assert r["baseline_metrics"]["selected"]==3 and r["baseline_metrics"]["unjudged"]==3
    assert r["holdout_ignored"]["noncandidate"]==1
    assert r["useful_candidate_count"]==1
    assert r["baseline_metrics"]["useful_recall"]==0.0
    assert r["proposed_metrics"]["useful_recall"]==1.0


def test_exact_baseline_kind_cap_and_canonical_request_integrity_digest():
    for kind,k in [("full",3),("abridged",5),("unknown",3)]:
        rejects(request(baseline_kind=kind,top_k=k))
    payload=request(baseline_kind="full",top_k=5)
    obj=DecisionUtilityRequest(**payload)
    r=shadow_decision_utility(obj)
    canon=json.dumps(obj.model_dump(mode="json"),sort_keys=True,separators=(",",":"),
                     ensure_ascii=False,allow_nan=False).encode("utf-8")
    assert r["request_sha256"]==hashlib.sha256(canon).hexdigest()
    assert r["baseline_kind"]=="full"
    assert r["cutoff_at"]==CUT and r["evaluation_at"]==EVAL
    assert shadow_decision_utility(obj)==r
    changed=shadow_decision_utility(DecisionUtilityRequest(**(payload|{"snapshot_sha256":"8"*64})))
    assert changed["request_sha256"]!=r["request_sha256"]
    normalized=evaluate(baseline_kind="full",top_k=5,
                        cutoff_at="2026-01-01T19:00:00-05:00")
    assert normalized["request_sha256"]==r["request_sha256"]
    assert normalized["cutoff_at"]==CUT


def test_eligible_total_cannot_be_below_distinct_observed_union():
    cases=[
        (["a"],["b"],[],2),
        (["a"],[],["b"],2),
        (["a"],["a","b"],["b","c"],3),
        (["a","c"],["b","c","d"],["a","b","e"],5),
    ]
    for ids,baseline,protected,bound in cases:
        c=[candidate(n,i+1,.5) for i,n in enumerate(ids)]
        kw=dict(candidates=c,baseline_ids=baseline,protected_ids=protected)
        rejects(request(**kw,eligible_total=bound-1))
        exact=evaluate(**kw,eligible_total=bound)
        assert exact["candidate_count"]==len(ids)
        assert exact["window_coverage"]==pytest.approx(len(ids)/bound)
        assert exact["eligible_total"]==bound
        unknown=evaluate(**kw,eligible_total=None)
        assert unknown["eligible_total"] is None and unknown["window_coverage"] is None
        bad=DecisionUtilityRequest.model_construct(**request(**kw,eligible_total=bound-1))
        with pytest.raises((ValueError,ValidationError)):
            shadow_decision_utility(bad)
    # Exact superseded fixture denominator4 is inconsistent with five distinct IDs.
    rejects(request(candidates=[candidate("binding-in",2,.8),candidate("ordinary",1,.9)],
                    baseline_kind="abridged",top_k=3,
                    baseline_ids=["outside-binding","ordinary","outside-other"],
                    protected_ids=["binding-in","outside-binding","outside-second"],
                    eligible_total=4))


def test_training_cutoff_distinct_from_snapshot_boundary():
    # This feedback is between training cutoff and pre-outcome snapshot.
    rejects(request(training=[feedback(event="late-train",episode="ep",at="2026-01-02T00:15:00Z")]))
    r=evaluate(training=[feedback(event="at-cut",episode="ep",at=CUT)])
    assert rows(r)["a"]["positive"]==1


def test_holdout_equal_snapshot_is_ineligible_but_one_microsecond_later_valid():
    rejects(request(holdout=[feedback(event="at-snapshot",episode=HELD,at=SNAP)]))
    r=evaluate(holdout=[feedback(event="after-snapshot",episode=HELD,at="2026-01-02T00:30:00.000001Z")])
    assert r["useful_candidate_count"]==1
    assert r["proposed_metrics"]["useful_recall"]==1.0
