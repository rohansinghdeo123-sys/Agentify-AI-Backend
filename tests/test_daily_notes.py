from datetime import date, datetime, timedelta, timezone

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.security import verify_firebase_user
from database import Base, get_db
from models import NotesStudyEvent, TestHistory as AssessmentHistory
from routers.study import router
from services import daily_notes_service as daily
from services.adaptive_notes_service import notes_response
from services.notes_material_service import _chemistry_checks, retrieve_material
from services.teacher_notes_service import teacher_curricula


@pytest.fixture
def workspace(monkeypatch):
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    clock = {"day": date(2026, 11, 1), "user": "student"}
    monkeypatch.setattr(daily, "study_date", lambda zone: clock["day"])
    with Session(engine) as db:
        app = FastAPI()
        app.include_router(router)
        app.dependency_overrides[get_db] = lambda: db
        app.dependency_overrides[verify_firebase_user] = lambda: {"uid": clock["user"]}
        with TestClient(app) as client:
            yield db, client, clock
    engine.dispose()


def test_chemistry_daily_modes_follow_scored_evidence_through_day_30(workspace):
    db, client, clock = workspace
    params = {"topic_id": "1.8", "subject": "Chemistry", "class_level": "Class 11", "study_timezone": "Asia/Kolkata"}
    url = "/notes/some_basic_concepts_of_chemistry"

    def open_notes():
        response = client.get(url, params=params)
        assert response.status_code == 200, response.text
        lesson = response.json()
        assert lesson["daily"]
        return lesson

    def check(plan, answer, *, assisted=False):
        task = plan["tasks"][0]
        response = client.post(f'/notes/daily/{plan["id"]}/events', json={
            "kind": "check", "skill_id": task["skill_id"], "item_id": task["check"]["id"],
            "answer": answer, "assisted": assisted,
        })
        assert response.status_code == 200, response.text
        return response.json()["feedback"]

    initial = open_notes()
    plan = initial["daily"]
    assert initial["saved_page_id"] in {p["id"] for p in initial["pages"]}
    assert plan["tasks"][0]["mode"] == "new_to_it"
    assert plan["tasks"][0]["blocks"]
    assert plan["tasks"][0]["skill_id"] == "1.8"
    assert {"answer", "accepted"}.isdisjoint(plan["tasks"][0]["check"])
    assert "accepted_answers" not in str(initial["pages"])
    assert check(plan, "M")["correct"] is True
    assert check(plan, "m")["correct"] is True  # An idempotent retry keeps the original receipt.
    assert open_notes()["daily"]["id"] == plan["id"]
    assert open_notes()["daily"]["tasks"][0]["mode"] == "new_to_it"

    clock["day"] = date(2026, 11, 2)
    next_plan = open_notes()["daily"]
    assert next_plan["tasks"][0]["mode"] == "know_the_basics"
    assert next_plan["tasks"][0]["check"]["kind"] == "application"
    assert check(next_plan, "0.5", assisted=True)["assisted"]

    clock["day"] = date(2026, 11, 20)
    later = open_notes()["daily"]
    assert later["tasks"][0]["check"]["kind"] == "application"
    assert check(later, "0.5000")["correct"] is True
    assert open_notes()["daily"]["tasks"][0]["mode"] == "know_the_basics"

    clock["day"] = date(2026, 11, 21)
    recall = open_notes()["daily"]
    assert recall["tasks"][0]["check"]["kind"] == "recall"
    assert check(recall, "1.0 mol")["correct"] is True

    clock["day"] = date(2026, 11, 30)
    confident = open_notes()
    assert confident["daily"]["tasks"][0]["mode"] == "mostly_confident"
    assert confident["daily"]["tasks"][0]["approach"] == "retrieve"
    assert confident["content_version"] == initial["content_version"]
    assert db.query(AssessmentHistory).count() == 0
    assert db.query(NotesStudyEvent).count() == 4

    clock["user"] = "another-student"
    assert open_notes()["daily"]["tasks"][0]["mode"] == "new_to_it"
    assert client.post(f'/notes/daily/{confident["daily"]["id"]}/events',
                       json={"kind": "time", "seconds": 20}).status_code == 404


def test_daily_cards_cover_reviewed_chemistry_scopes(workspace):
    db, _, _ = workspace
    graded_skills = set()
    for chapter in teacher_curricula():
        for unit in chapter["units"]:
            material = retrieve_material(db, chapter, unit)
            for skill in unit["ncert_subtopics"]:
                grades = [item for item in daily._checks(material["sections"], skill["id"]) if item["accepted"]]
                if grades:
                    graded_skills.add(skill["id"])
                    assert {item["kind"] for item in grades} == {"core", "application", "recall"}
            reader = notes_response(db, chapter["chapter_slug"], unit["id"], "audit", subject="Chemistry",
                                    class_level="Class 11", study_timezone="Asia/Kolkata")
            assert reader["daily"]["tasks"][0]["blocks"] or reader["daily"]["tasks"][0]["page_id"]
            assert reader["daily"]["tasks"][0]["mode"] == "new_to_it"
    assert graded_skills == set(_chemistry_checks())


def test_delayed_recall_ignores_same_day_and_two_misses_restore_scaffolding():
    day = date(2026, 11, 4)

    def event(kind, item, offset, correct=True):
        return NotesStudyEvent(kind=kind, item_id=item, study_date=day + timedelta(days=offset),
                               correct=correct, assisted=False)

    events = [event("core", "one", 0), event("application", "two", 0), event("recall", "three", 0)]
    assert daily.progress(events)[0] == "know_the_basics"
    events.append(event("recall", "three", 1))
    assert daily.progress(events)[0] == "mostly_confident"
    events.append(event("recall", "three", 4, False))
    assert daily.progress(events)[0:3:2] == ("mostly_confident", 1)
    events.append(event("application", "four", 5, False))
    assert daily.progress(events)[0] == "new_to_it"
    events.append(event("core", "five", 6))
    assert daily.progress(events)[0] == "know_the_basics"


def test_study_day_uses_timezone_and_falls_back_safely():
    now = datetime(2026, 11, 29, 20, tzinfo=timezone.utc)
    assert daily.study_date("Asia/Kolkata", now) == date(2026, 11, 30)
    assert daily.study_date("invalid/timezone", now) == now.date()
