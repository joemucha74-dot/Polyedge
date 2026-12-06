from app.decision_intelligence import resolve_entity, classify_event, evidence_consensus, decision_candidate

def test_entity_exact_alias_and_fuzzy_resolution():
    rows=[{"id":"1","name":"Manchester City","aliases":["Man City"]},{"id":"2","name":"Manchester United"}]
    assert resolve_entity("Man City",rows)["entity"]["id"] == "1"
    assert resolve_entity("unrelated",rows)["status"] == "unresolved"

def test_entity_ambiguous_does_not_guess():
    rows=[{"id":"1","name":"New York City"},{"id":"2","name":"New York State"}]
    result=resolve_entity("New York",rows)
    assert result["status"] == "ambiguous" and result["entity"] is None

def test_event_family_classifier():
    assert classify_event("Will the Fed cut rates?") == "macro"
    assert classify_event("Will Arsenal win the match?") == "sports"
    assert classify_event("Who wins the presidential election?") == "politics"

def test_evidence_conflict_is_detected():
    rows=[{"title":"Candidate wins election","credibility_score":.9},{"title":"Candidate loses election","credibility_score":.9}]
    assert evidence_consensus(rows)["status"] == "conflicted"

def test_no_evidence_abstains():
    assert evidence_consensus([])["status"] == "no_directional_evidence"

def test_decision_is_paper_only_and_validation_gated():
    result=decision_candidate("Will bitcoin rise?",None,.7,.6,.1,[],{"status":"insufficient_sample"})
    assert result["live_execution_authorized"] is False
    assert result["research_candidate"] is False
    assert result["specialist_model"]["status"] == "specialist_template_not_trained"

def test_validation_and_edge_gate_can_rank_paper_candidate():
    result=decision_candidate("Will bitcoin rise?",None,.75,.6,0.0,[],{"status":"evaluated","brier_skill_vs_market_prior":.1,"test_n":30})
    assert result["research_candidate"] is True
    assert result["paper_only"] is True
    assert result["live_execution_authorized"] is False
