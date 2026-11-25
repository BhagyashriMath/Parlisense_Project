"""
Comprehensive Test Suite for AI Parliament Monitoring System
Validates all 8 core modules, rule triggers, scoring calculation, and error handlers.
"""

import os
import pytest
from modules.speech import SpeechRecognizer
from modules.agenda import AgendaAnalyzer
from modules.emotion import EmotionAnalyzer
from modules.offensive import OffensiveLanguageDetector
from modules.vision import VisionTracker
from modules.noise import NoiseAnalyzer
from modules.disruption import DisruptionDetector
from modules.scoring import MemberScoringEngine
from modules.rule_engine import RuleEngine
from modules.agenda_sbert import AgendaRelevanceDetector
from modules.movement_tracker import (
    MovementTracker,
    BOUNDARY_GRACE_FRAMES,
    MISSING_GRACE_FRAMES,
    box_overlaps_boundary,
)

def test_speech_recognizer():
    sr = SpeechRecognizer()
    assert sr.status in ["ACTIVE", "ACTIVE_FALLBACK"]
    res = sr.process_live_stream_chunk(b"", "M001")
    assert "text" in res
    assert res["status"] == "SUCCESS"

def test_agenda_analyzer():
    aa = AgendaAnalyzer()
    on_topic = aa.analyze_relevance("Honourable Speaker, the digital education grants and school infrastructure are essential.")
    assert on_topic["is_on_topic"] is True
    assert on_topic["relevance_percentage"] >= 50

    off_topic = aa.analyze_relevance("Let us talk about cricket match tickets and vacation resorts.")
    assert off_topic["is_on_topic"] is False
    assert off_topic["relevance_percentage"] < 50

def test_emotion_analyzer():
    ea = EmotionAnalyzer()
    calm_res = ea.analyze("I respectfully refer to clause 4.", audio_db=52.0)
    assert calm_res["emotion"] in ["Calm", "Neutral"]

    heated_res = ea.analyze("This is outrageous, scandalous, and an unacceptable lie!", audio_db=84.0)
    assert heated_res["emotion"] in ["Heated", "Angry"]
    assert heated_res["is_heated"] is True

def test_offensive_detector():
    od = OffensiveLanguageDetector()
    safe = od.detect("The honourable member raised a valid point.")
    assert safe["is_offensive"] is False

    normal_house = od.detect("You are in this house and I support this bill.")
    assert normal_house["is_offensive"] is False

    normal_edu = od.detect("Thank you speaker I want to talk about our education system.")
    assert normal_edu["is_offensive"] is False

    offensive = od.detect("You are an idiot, a thief and a corrupt liar!")
    assert offensive["is_offensive"] is True
    assert len(offensive["flagged_words"]) >= 1

def test_vision_tracker():
    vt = VisionTracker()
    out = vt.process_frame(active_speaker_seat="S01")
    assert out["total_persons_detected"] >= 1
    assert "S01" in out["seat_status"]
    assert out["seat_status"]["S01"]["is_active_speaker"] is True

def test_noise_analyzer():
    na = NoiseAnalyzer()
    normal = na.analyze_level(simulated_db=52.0)
    assert normal["category"] == "Normal Noise"
    assert normal["is_high_noise"] is False

    high = na.analyze_level(simulated_db=86.0)
    assert high["category"] == "High Noise"
    assert high["is_high_noise"] is True

def test_disruption_detector():
    dd = DisruptionDetector()
    normal = dd.detect(["M001"], 55.0, "Neutral", False)
    assert normal["is_disrupted"] is False

    disrupted = dd.detect(["M001", "M002", "M005"], 86.0, "Angry", True)
    assert disrupted["is_disrupted"] is True
    assert disrupted["multiple_speakers"] is True

def test_member_scoring():
    scorer = MemberScoringEngine()
    member = {"member_id": "M001", "name": "Dr. Rajeshwar Sharma", "seat_id": "S01", "allocated_time_seconds": 300}
    history = {
        "speaking_time_seconds": 250,
        "speaking_turns": 2,
        "avg_agenda_relevance": 92.0,
        "time_violations": 0,
        "seat_violations": 0,
        "offensive_count": 0,
        "interruption_count": 0,
        "presence_ratio": 1.0
    }
    card = scorer.compute_scorecard(member, history)
    assert card["overall_score"] >= 85
    assert "A" in card["grade"]

def test_rule_engine_all_rules():
    re_engine = RuleEngine()
    
    # 1. Speaking time rule test
    r1_input = {"speaking_time": 450, "allocated_time": 300, "noise_level": 50, "agenda_relevance": 0.9, "emotion": "neutral", "offensive": False, "movement_status": "normal", "emergency": False}
    res1 = re_engine.evaluate(r1_input, {"allocated_time_seconds": 300})
    assert any(a["rule_id"] == "RULE_1_SPEAKING_TIME" for a in res1["alerts"])

    # 2. High noise rule test
    r2_input = {"speaking_time": 100, "noise_level": 88, "agenda_relevance": 0.9, "emotion": "neutral", "offensive": False, "movement_status": "normal", "emergency": False}
    res2 = re_engine.evaluate(r2_input)
    assert any(a["rule_id"] == "RULE_2_HIGH_NOISE" for a in res2["alerts"])

    # 3. Offensive language critical rule test
    r5_input = {"speaking_time": 100, "noise_level": 60, "agenda_relevance": 0.9, "emotion": "neutral", "offensive": True, "flagged_words": ["liar"], "movement_status": "normal", "emergency": False}
    res5 = re_engine.evaluate(r5_input)
    assert any(a["rule_id"] == "RULE_5_OFFENSIVE_LANGUAGE" and a["severity"] == "CRITICAL" for a in res5["alerts"])

    # 4. Emergency rule test
    r8_input = {"speaking_time": 100, "noise_level": 60, "agenda_relevance": 0.9, "emotion": "neutral", "offensive": False, "movement_status": "normal", "emergency": True}
    res8 = re_engine.evaluate(r8_input)
    assert any(a["rule_id"] == "RULE_8_EMERGENCY_BUTTON" and a["severity"] == "CRITICAL" for a in res8["alerts"])


def _make_tracker():
    tracker = MovementTracker.__new__(MovementTracker)
    tracker.model_path = ""
    tracker.model = None
    tracker.status = "ACTIVE_TEST"
    tracker._track_counter = 0
    tracker._consecutive_misses = 0
    tracker._missing_alerted = False
    tracker._consecutive_violations = 0
    tracker._boundary_alerted = False
    tracker._last_track_id = 1
    tracker._was_detected = False
    return tracker


def test_movement_tracker_full_exit_rule():
    bnd = {"x1": 10.0, "y1": 5.0, "x2": 90.0, "y2": 84.0}
    tracker = _make_tracker()

    # 1. Center outside (cx=92.5 > 90), but bbox still overlaps boundary (nx1=85 <= 90) -> NO alert
    assert box_overlaps_boundary(85.0, 20.0, 100.0, 80.0, bnd) is True
    partial_det = [{"idx": 0, "cx": 92.5, "cy": 50.0, "nx1": 85.0, "ny1": 20.0, "nx2": 100.0, "ny2": 80.0, "conf": 0.9, "inside": True}]
    for _ in range(5):
        res = tracker._on_detections(partial_det, bnd, "M001", "S01")
        assert res["inside_boundary"] is True
        assert res["alert_type"] == "NONE"
        assert res["is_new_alert"] is False

    # 2. Completely outside boundary (nx1=91 > 90) -> suppressed for < BOUNDARY_GRACE_FRAMES, then fires once
    assert box_overlaps_boundary(91.0, 20.0, 99.0, 80.0, bnd) is False
    outside_det = [{"idx": 0, "cx": 95.0, "cy": 50.0, "nx1": 91.0, "ny1": 20.0, "nx2": 99.0, "ny2": 80.0, "conf": 0.9, "inside": False}]
    for _ in range(BOUNDARY_GRACE_FRAMES - 1):
        res = tracker._on_detections(outside_det, bnd, "M001", "S01")
        assert res["alert_type"] == "NONE"

    res_alert = tracker._on_detections(outside_det, bnd, "M001", "S01")
    assert res_alert["inside_boundary"] is False
    assert res_alert["alert_type"] == "BOUNDARY_VIOLATION"
    assert res_alert["is_new_alert"] is True

    res_repeat = tracker._on_detections(outside_det, bnd, "M001", "S01")
    assert res_repeat["alert_type"] == "BOUNDARY_VIOLATION"
    assert res_repeat["is_new_alert"] is False

    # 3. Background passerby outside boundary while member is inside -> NO alert
    two_dets = [
        {"idx": 0, "cx": 50.0, "cy": 50.0, "nx1": 30.0, "ny1": 20.0, "nx2": 70.0, "ny2": 80.0, "conf": 0.9, "inside": True},
        {"idx": 1, "cx": 95.0, "cy": 40.0, "nx1": 91.0, "ny1": 20.0, "nx2": 99.0, "ny2": 60.0, "conf": 0.7, "inside": False},
    ]
    res_bg = tracker._on_detections(two_dets, bnd, "M001", "S01")
    assert res_bg["inside_boundary"] is True
    assert res_bg["alert_type"] == "NONE"

    # 4. Missing grace frames -> PERSON_MISSING fires once
    for _ in range(MISSING_GRACE_FRAMES - 1):
        res_m = tracker._on_no_detection("M001", "S01", bnd)
        assert res_m["alert_type"] == "NONE"
    res_missing = tracker._on_no_detection("M001", "S01", bnd)
    assert res_missing["alert_type"] == "PERSON_MISSING"
    assert res_missing["is_new_alert"] is True
    res_still = tracker._on_no_detection("M001", "S01", bnd)
    assert res_still["alert_type"] == "PERSON_STILL_MISSING"
    assert res_still["is_new_alert"] is False


def test_agenda_sbert_no_false_alerts_on_normal_speech():
    detector = AgendaRelevanceDetector()
    agenda = "Digital Education & AI Governance Bill 2026"
    for phrase in [
        "Thank you speaker I want to talk about our education system.",
        "We need better facilities for students and teachers in rural schools.",
        "Yes sir I agree with the honourable minister.",
    ]:
        res = detector.analyse(phrase, agenda)
        assert res["fire_alert"] is False

if __name__ == "__main__":
    pytest.main(["-v", "tests/test_modules.py"])
