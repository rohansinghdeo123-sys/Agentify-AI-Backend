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
from services import notes_answer_grading as grading
from services.content_release_readiness import content_release_readiness
from services.notes_material_service import _chemistry_checks, retrieve_material
from services.teacher_notes_service import teacher_curricula
from services.adaptive_notes_service import retrieve_context
from services.study_route_service import start_route
from scripts.audit_notes_endpoints import _restore_sources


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


def _measurement_check(client):
    response = client.get("/notes/some_basic_concepts_of_chemistry", params={
        "topic_id": "1.3", "subject": "Chemistry", "class_level": "Class 11", "study_timezone": "Asia/Kolkata",
    })
    assert response.status_code == 200, response.text
    return response.json()["daily"]


def test_student_measurement_answer_earns_credit_and_unlocks_application(workspace, monkeypatch):
    db, client, clock = workspace
    def unexpected_review(*args, **kwargs):
        pytest.fail("The common paraphrase should be graded without a model.")
    monkeypatch.setattr(grading.model_gateway, "complete", unexpected_review)

    plan = _measurement_check(client)
    task = plan["tasks"][0]
    assert task["check"]["question"] == "A physical measurement states a number and what else?"
    response = client.post(f'/notes/daily/{plan["id"]}/events', json={
        "kind": "check", "skill_id": "1.3", "item_id": task["check"]["id"], "answer": "Unit of Measurement",
    })
    assert response.status_code == 200
    assert response.json()["feedback"]["correct"] is True
    assert db.query(NotesStudyEvent).one().correct is True
    clock["day"] += timedelta(days=1)
    assert _measurement_check(client)["tasks"][0]["mode"] == "know_the_basics"


def test_model_failure_keeps_answer_retryable_and_wrong_answer_remains_wrong(workspace, monkeypatch):
    db, client, clock = workspace
    plan = _measurement_check(client)
    url = f'/notes/daily/{plan["id"]}/events'
    payload = {"kind": "check", "skill_id": "1.3", "item_id": plan["tasks"][0]["check"]["id"],
               "answer": "It should also state a second number, rather than a unit."}
    monkeypatch.setattr(grading, "enforce_user_quota", lambda uid, quota: None)
    monkeypatch.setattr(grading.model_gateway, "complete", lambda *args, **kwargs: "provider error content")
    failed = client.post(url, json=payload)
    assert failed.status_code == 503
    assert db.query(NotesStudyEvent).count() == 0
    assert _measurement_check(client)["tasks"][0]["feedback"] is None

    monkeypatch.setattr(grading.model_gateway, "complete", lambda *args, **kwargs: '{"verdict":"incorrect"}')
    marked = client.post(url, json=payload)
    assert marked.status_code == 200
    assert marked.json()["feedback"]["correct"] is False
    assert db.query(NotesStudyEvent).one().correct is False
    clock["day"] += timedelta(days=1)
    assert _measurement_check(client)["tasks"][0]["mode"] == "new_to_it"


def test_every_released_chemistry_subtopic_reaches_all_three_modes(workspace):
    db, client, clock = workspace
    _restore_sources(db)
    assert content_release_readiness(db)["graded_notes"] == {
        "ready": True, "covered_subtopics": 129, "expected_subtopics": 129,
    }
    covered_skills = set()
    stages = [("new_to_it", "core"), ("know_the_basics", "application"),
              ("know_the_basics", "recall"), ("mostly_confident", None)]
    for chapter in teacher_curricula():
        for unit in chapter["units"]:
            material = retrieve_material(db, chapter, unit)
            assert not material["missing_subtopics"], unit["id"]
            for skill in unit["ncert_subtopics"]:
                sid = skill["id"]
                covered_skills.add(sid)
                bank = {item["kind"]: item for item in daily._checks(material["sections"], sid) if item["accepted"]}
                assert set(bank) == {"core", "application", "recall"}, sid
                assert len({item["id"] for item in bank.values()}) == 3, sid
                assert all(item["source_pages"] and item["answer"].strip() for item in bank.values()), sid
                previous_version = None
                teaching_versions = {}
                for day, (mode, kind) in enumerate(stages, 1):
                    clock["day"] = date(2026, 11, day)
                    response = client.get(f'/notes/{chapter["chapter_slug"]}', params={
                        "topic_id": sid, "class_level": chapter["class_level"], "subject": chapter["subject"],
                        "study_timezone": "Asia/Kolkata",
                    })
                    assert response.status_code == 200, (sid, response.text)
                    notes = response.json()
                    assert not previous_version or notes["content_version"] == previous_version, sid
                    previous_version = notes["content_version"]
                    plan = notes["daily"]
                    assert [task["skill_id"] for task in plan["tasks"]] == [sid]
                    task = plan["tasks"][0]
                    assert task["mode"] == mode, (sid, day, task["mode"])
                    assert task["pages"] and task["blocks"], sid
                    assert all(sid in page["source_section_ids"] and page["source_types"] == ["NCERT"]
                               for page in task["pages"]), sid
                    teaching_versions.setdefault(task["teaching_mode"], task["content_version"])
                    if day == 4:
                        assert len(set(teaching_versions.values())) == 3, sid
                    if not kind:
                        continue
                    item = task["check"]
                    assert item["kind"] == kind and item["id"] == bank[kind]["id"], (sid, day, item)
                    assert {"answer", "accepted", "accepted_answers"}.isdisjoint(item)
                    result = client.post(f'/notes/daily/{plan["id"]}/events', json={
                        "kind": "check", "skill_id": sid, "item_id": item["id"], "answer": bank[kind]["accepted"][0],
                    })
                    assert result.status_code == 200 and result.json()["feedback"]["correct"] is True, (sid, result.text)
    assert covered_skills == set(_chemistry_checks())
    assert len(covered_skills) == 129
    assert db.query(NotesStudyEvent).filter(NotesStudyEvent.correct.is_(True)).count() == 387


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


def test_self_checks_cannot_shift_the_due_date_of_an_earned_recall():
    day = date(2026, 11, 4)
    events = [
        NotesStudyEvent(kind="core", item_id="one", study_date=day, correct=True),
        NotesStudyEvent(kind="application", item_id="two", study_date=day, correct=True),
        NotesStudyEvent(kind="recall", item_id="three", study_date=day + timedelta(days=1), correct=True),
        NotesStudyEvent(kind="self_check", item_id="four", study_date=day + timedelta(days=3)),
    ]
    assert daily.progress(events)[:2] == ("mostly_confident", day + timedelta(days=4))


def test_planning_default_redox_pages_replan_resume_and_open_exact_passage(workspace):
    db, client, clock = workspace
    _restore_sources(db)
    chapter = teacher_curricula()[6]
    unit = chapter["units"][0]
    url = f'/notes/{chapter["chapter_slug"]}'
    params = {"topic_id": unit["id"], "class_level": "Class 11", "subject": "Chemistry",
              "study_timezone": "Asia/Kolkata", "planned": True}

    def open_lesson(minutes=None):
        if minutes:
            start_route(db, user_id=clock["user"], class_level="Class 11", subject="Chemistry",
                        selections=[{"chapter_ref": chapter["chapter_slug"], "chapter_proficiency": "mostly_confident"}],
                        study_time_today=minutes)
            db.commit()
        response = client.get(url, params=params)
        assert response.status_code == 200, response.text
        return response.json()

    short = open_lesson("15")
    long = open_lesson("60")
    assert long["estimated_minutes"] == short["estimated_minutes"] == unit["estimated_minutes"]
    assert long["daily"]["budget_minutes"] > short["daily"]["budget_minutes"]
    assert long["daily"]["id"] != short["daily"]["id"]
    assert long["study_session"]["remaining_seconds"] > short["study_session"]["remaining_seconds"]
    task = long["daily"]["tasks"][0]
    taught = task["pages"]
    assert len(taught) > len(short["daily"]["tasks"][0]["pages"]) > 0
    assert task["teaching_mode"] == "new_to_it" and long["proficiency"] == "mostly_confident"
    assert task["content_version"] != long["content_version"]
    assert taught[0]["objective"] and taught[0]["title"] == "Redox reactions"
    assert [block["kind"] for block in taught[0]["blocks"]] == [
        "definition", "explanation", "terms", "prerequisite", "example",
    ]
    assert any(page.get("flow") for page in taught)
    assert any(len(block.get("worked_steps", [])) >= 4 for page in taught for block in page["blocks"])

    page_one, page_two = taught[:2]
    event_url = f'/notes/daily/{long["daily"]["id"]}/events'
    position = {"kind": "position", "skill_id": task["skill_id"], "navigation_id": "student-tab",
                "page_id": page_two["id"], "sequence": 2, "completed_page_ids": [page_one["id"]]}
    assert client.post(event_url, json=position).status_code == 200
    assert client.post(event_url, json={**position, "page_id": "other-topic"}).status_code == 422
    assert client.post(event_url, json={**position, "page_id": page_one["id"], "sequence": 1}).status_code == 200
    opened = open_lesson()
    current = opened["daily"]["tasks"][0]
    assert current["saved_page_id"] == page_two["id"]
    assert current["completed_page_ids"] == [page_one["id"]]
    assert opened["completed_page_ids"] == []
    assert db.query(NotesStudyEvent).filter(NotesStudyEvent.kind == "page_read").count() == 1
    assert db.query(AssessmentHistory).count() == 0

    reference = client.get(url, params={**params, "reference_only": True,
                                       "content_version": task["content_version"]})
    assert reference.status_code == 200
    assert reference.json()["pages"][page_two["page_number"] - 1] == page_two
    context = retrieve_context(db, chapter["chapter_slug"], unit["id"], subject="Chemistry", class_level="Class 11",
                               content_version=task["content_version"], page_id=page_two["id"],
                               page_number=page_two["page_number"], block_id=page_two["blocks"][0]["id"],
                               subtopic_ids=page_two["source_section_ids"])
    assert context["matched_sections"] == [page_two["id"]]
    assert "Selected teaching passage" in context["context"]
    assert "Learning for the First Time" in context["context"]
    assert "Earlier concept from the same subtopic" in context["context"]
    clock["day"] += timedelta(days=1)
    tomorrow_task = open_lesson()["daily"]["tasks"][0]
    assert page_one["id"] not in {page["id"] for page in tomorrow_task["pages"]}
    assert tomorrow_task["mode"] == "new_to_it"

    clock["user"] = "another-student"
    assert client.post(event_url, json=position).status_code == 404
