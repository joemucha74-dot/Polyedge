from app.research_metrics import forecast_performance


def test_performance_uses_resolved_binary_records_and_reports_small_sample():
    rows=[{"probability":.8,"outcome":1,"category":"sports","confidence":"High"},
          {"probability":.2,"outcome":0,"category":"sports","confidence":"Low"},
          {"probability":.9,"outcome":0,"category":"macro","confidence":"High"},
          {"probability":.7,"outcome":None,"category":"macro"}]
    result=forecast_performance(rows)
    assert result["sample_size"]==3
    assert result["sample_status"]=="insufficient_for_reliable_calibration"
    assert result["brier_score"] is not None and result["log_loss"] is not None
    assert sum(x["count"] for x in result["calibration_bins"])==3


def test_empty_and_invalid_records_do_not_create_fake_metrics():
    result=forecast_performance([{"probability":.5,"outcome":2},{"probability":"bad","outcome":1}])
    assert result["sample_size"]==0
    assert result["brier_score"] is None
    assert result["sample_status"]=="insufficient_data"


def test_perfect_forecasts_score_zero_brier():
    result=forecast_performance([{"probability":1,"outcome":1},{"probability":0,"outcome":0}])
    assert result["brier_score"]==0
    assert result["accuracy_at_50"]==1
