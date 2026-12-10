"""Private, evidence-led daily notes over the existing source-bound reader."""

from copy import deepcopy
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from sqlalchemy import func
from sqlalchemy.exc import IntegrityError

from models import AdaptiveNoteLesson, NotesStudyDay, NotesStudyEvent
from services.notes_answer_grading import deterministic_grade, review_answer
from services.notes_material_service import digest
from services.notes_scope_service import identity


def study_date(zone, now=None):
    try:
        local = ZoneInfo(zone)
    except (ValueError, ZoneInfoNotFoundError, TypeError):
        local = timezone.utc
    return (now or datetime.now(timezone.utc)).astimezone(local).date()


def _insert_once(db, record):
    try:
        with db.begin_nested():
            db.add(record)
            db.flush()
        return record
    except IntegrityError:
        return db.get(type(record), record.id)


def progress(events):
    """Reconstruct scaffolding and spacing from ordered, attributable evidence."""
    core = application = recall = latest = latest_self_check = None
    reviews = misses = 0
    for event in events:
        if event.assisted or event.kind in {"time", "read", "page_read"}:
            continue
        if event.kind == "self_check":
            latest_self_check = event
            continue
        latest = event
        if event.correct is False:
            misses += 1
            reviews = 0
            if misses >= 2:
                core = application = recall = None
            continue
        if event.correct is not True:
            continue
        misses = 0
        if event.kind == "core" and core is None:
            core = event
        elif event.kind == "application" and core and event.item_id != core.item_id:
            application = application or event
        elif event.kind == "recall" and application and event.study_date > application.study_date:
            if event.item_id not in {core.item_id, application.item_id}:
                recall = event
                reviews += 1
    mode = "mostly_confident" if recall else "know_the_basics" if core else "new_to_it"
    due = None
    if latest and core:
        due = latest.study_date + timedelta(days=(1, 3, 7, 14, 30)[min(reviews, 4)])
    elif latest_self_check and not misses:
        due = latest_self_check.study_date + timedelta(days=3)
    return mode, due, misses, bool(application)


def _checks(sections, skill, pages=()):
    checks = {}
    for section in sections:
        if skill not in section["subtopic_ids"]:
            continue
        for item in [*section.get("questions", []), *section.get("daily_checks", [])]:
            ids = item.get("source_section_ids") or item.get("subtopic_ids") or section["subtopic_ids"]
            question, answer = item.get("question"), item.get("answer")
            if ids != [skill] or not all(isinstance(v, str) and v.strip() for v in (question, answer)):
                continue
            accepted = item.get("accepted_answers")
            kind = item.get("evidence_kind")
            graded = (kind in {"core", "application", "recall"} and isinstance(accepted, list)
                      and bool(accepted) and all(isinstance(v, str) and v.strip() for v in accepted))
            item_id = digest([skill, " ".join(question.casefold().split())])
            if not graded and item_id in checks:
                continue
            checks[item_id] = {"id": item_id, "kind": kind if graded else "self_check",
                               "question": question, "answer": answer, "accepted": accepted if graded else [],
                               "source_pages": item.get("source_pages", section.get("source_pages", []))}
    if not checks:
        for page in pages:
            for item in page.get("interrupts", []):
                if item.get("source_section_ids") == [skill] and item.get("answer"):
                    item_id = digest([skill, " ".join(item["question"].casefold().split())])
                    checks[item_id] = {"id": item_id, "kind": "self_check", "question": item["question"],
                                       "answer": item["answer"], "accepted": [], "source_pages": page.get("source_pages", [])}
    return list(checks.values())


def _choose_check(bank, events, mode, due, today, applied, *, recall_only=False):
    tried = {e.item_id for e in events if e.study_date == today}
    lately = {e.item_id: e.study_date for e in events}
    recall_due = applied and due and due <= today
    if recall_only:
        kinds = ("recall", "self_check") if recall_due else ("self_check",)
    elif mode == "new_to_it":
        kinds = ("core", "self_check")
    elif recall_due:
        kinds = ("recall", "application", "self_check")
    elif not applied:
        kinds = ("application", "self_check")
    else:
        # Preserve the recall date once application has been demonstrated.
        # A recap while waiting must not reset the spacing interval.
        kinds = ("self_check",)
    for kind in kinds:
        available = [item for item in bank if item["kind"] == kind and item["id"] not in tried]
        if available:
            return min(available, key=lambda item: lately.get(item["id"], date.min))
    return None


def _public(db, row):
    lesson = row.lesson
    read_keys = {task["skill_id"]: _read_key(row, task["skill_id"]) for task in lesson["tasks"]}
    check_keys = {task["skill_id"]: _check_key(row, task) for task in lesson["tasks"] if task.get("check")}
    saved = {event.id: event for event in db.query(NotesStudyEvent).filter(
        NotesStudyEvent.id.in_([*read_keys.values(), *check_keys.values()]),
    ).all()}
    versions = {task["content_version"] for task in lesson["tasks"] if task.get("content_version")}
    editions = {edition.content_version: edition.payload_json for edition in db.query(AdaptiveNoteLesson).filter(
        AdaptiveNoteLesson.content_version.in_(versions),
        AdaptiveNoteLesson.curriculum_key == row.curriculum_key, AdaptiveNoteLesson.unit_id == row.unit_id,
    ).all()} if versions else {}
    tasks = []
    for task in lesson["tasks"]:
        skill = task["skill_id"]
        item = task.get("check")
        prior = saved.get(check_keys.get(skill))
        edition = editions.get(task.get("content_version"), {})
        page_ids = set(task.get("page_ids", []))
        pages = [page for page in edition.get("pages", []) if page["id"] in page_ids]
        reader = lesson.get("reader", {}).get(skill, {})
        tasks.append({**task, "pages": pages, "content_version": edition.get("content_version"),
                      "explanation_style": edition.get("explanation_style"), "source_fingerprint": edition.get("source_fingerprint"),
                      "blocks": task.get("blocks", pages[0]["blocks"] if pages else []),
                      "saved_page_id": reader.get("page"),
                      "completed_page_ids": reader.get("completed", []),
                      "recap": _recap(pages, task["approach"]),
                      "read": read_keys[skill] in saved,
                      "check": (
            {k: item.get(k) for k in ("id", "kind", "question", "source_pages")} if item else None
        ), "feedback": _feedback(prior, item) if prior else None})
    return {"id": row.id, "study_date": row.study_date.isoformat(), "tasks": tasks,
            "budget_minutes": lesson["budget_minutes"]}


def _recap(pages, approach):
    from services.adaptive_content_compiler import teaching_recap
    if not pages or pages[-1].get("recap"):
        return None
    mode = {"foundation": "new_to_it", "repair": "new_to_it", "apply": "know_the_basics", "retrieve": "mostly_confident"}[approach]
    return teaching_recap(pages, mode)


def daily_notes(db, user_id, material, full_lesson, topic_id, allocated_minutes, zone, *, lesson_for_mode,
                requested_minutes=None, session_key=None, reading_pace=1.0):
    pages = full_lesson["pages"]
    if not user_id or not pages:
        return None
    today = study_date(zone)
    unit = material["unit"]
    curriculum = material["curriculum"]["curriculum_key"]
    covered = {sid for section in material["sections"] for sid in section["subtopic_ids"]}
    explicit = next((s["id"] for s in unit["ncert_subtopics"] if topic_id and identity(topic_id) == identity(s["id"])), None)
    skills = [s for s in unit["ncert_subtopics"] if s["id"] in covered and (not explicit or s["id"] == explicit)]
    if not skills:
        return None
    minutes = round(max(0, allocated_minutes), 2) if allocated_minutes is not None else 15
    approved_checks = [s.get("daily_checks", []) for s in material["sections"]]
    day_id = digest(["notes_v2", user_id, curriculum, unit["id"], explicit, today, zone,
                     full_lesson["content_version"], approved_checks, requested_minutes, session_key])
    row = db.get(NotesStudyDay, day_id)
    if row:
        return _public(db, row)
    if minutes <= 0:
        return None

    events = db.query(NotesStudyEvent).filter_by(
        user_id=user_id, curriculum_key=curriculum, unit_id=unit["id"],
    ).filter(NotesStudyEvent.study_date < today, NotesStudyEvent.kind.in_(("core", "application", "recall", "self_check", "read", "page_read"))).order_by(
        NotesStudyEvent.study_date, NotesStudyEvent.created_at, NotesStudyEvent.id,
    ).all()
    history = {s["id"]: [] for s in skills}
    for event in events:
        if event.skill_id in history:
            history[event.skill_id].append(event)
    stats = {skill: progress(known) for skill, known in history.items()}
    seconds, active_days = db.query(func.sum(NotesStudyEvent.seconds), func.count(func.distinct(NotesStudyEvent.study_date))).filter_by(user_id=user_id, kind="time").filter(
        NotesStudyEvent.study_date >= today - timedelta(days=7), NotesStudyEvent.study_date < today,
    ).one()
    if active_days >= 2 and seconds < active_days * 180:
        reading_pace *= 1.2

    def priority(skill):
        mode, due, misses, _ = stats[skill]
        return (not bool(misses), not bool(due and due <= today),
                any(event.kind in {"read", "page_read"} for event in history[skill]),
                bool(history[skill]), mode != "new_to_it", due or date.max)

    from services.adaptive_notes_service import page_minutes
    tasks, remaining = [], minutes
    estimated, selected_anchors = {}, set()
    for skill in sorted(skills, key=lambda s: priority(s["id"])):
        sid = skill["id"]
        mode, due, misses, applied = stats[sid]
        recall_only = bool(due and due <= today and applied and not misses)
        # Once a skill is established, spend today's time on due recall,
        # misconceptions or new material in the selected Planning topic.
        if tasks and mode == "mostly_confident" and not (recall_only or misses):
            continue
        approach = ("repair" if misses else "retrieve" if recall_only or mode == "mostly_confident"
                    else "foundation" if mode == "new_to_it" else "apply")
        teaching_mode = "new_to_it" if approach == "repair" else mode
        edition = lesson_for_mode(teaching_mode)
        # A verified explanation may cover inseparable concepts in one
        # mapped page. Keep the page whole and surface it at most once.
        candidates = [page for page in edition["pages"]
                      if sid in page["source_section_ids"] and page["content_anchor"] not in selected_anchors]
        if not candidates:
            continue
        if not (recall_only or misses or mode == "mostly_confident"):
            read_pages = {event.item_id for event in history[sid] if event.kind == "page_read"}
            candidates = [page for page in candidates if page["id"] not in read_pages] or candidates
        costs = estimated.get(teaching_mode)
        if costs is None:
            costs = estimated[teaching_mode] = page_minutes(edition["pages"], unit)
        bank = _checks(material["sections"], sid, edition["pages"])
        chosen = _choose_check(bank, history[sid], mode, due, today, applied, recall_only=recall_only)
        available = remaining - (0.75 if chosen else 0)
        selected = []
        for page in candidates:
            cost = costs[page["id"]] * reading_pace
            if cost > available and (selected or tasks):
                break
            selected.append(page["id"])
            selected_anchors.add(page["content_anchor"])
            available -= cost
        if not selected:
            continue
        remaining = available
        source = next((p for p in pages if sid in p["source_section_ids"]), None)
        tasks.append({"skill_id": sid, "title": skill["title"], "mode": mode, "teaching_mode": teaching_mode,
                      "approach": approach, "due": due.isoformat() if due else None, "recall_only": recall_only,
                      "page_id": source["id"] if source else None, "check": chosen,
                      "content_version": edition["content_version"], "page_ids": selected,
                      "more_pages": len(selected) < len(candidates), "needs_more_time": available < 0})
        if remaining <= 0:
            break
    if not tasks:
        return None
    row = _insert_once(db, NotesStudyDay(id=day_id, user_id=user_id, curriculum_key=curriculum, unit_id=unit["id"],
                                        study_date=today, lesson={"tasks": tasks, "budget_minutes": minutes, "zone": zone}))
    return _public(db, row)


def _read_key(row, skill):
    if not any(task.get("content_version") for task in row.lesson["tasks"]):
        return digest([row.id, skill, "read"])
    return digest([row.user_id, row.curriculum_key, row.unit_id, skill, row.study_date, "read"])


def _save_position(db, row, skill, page_id, completed, navigation_id, sequence):
    # A single plan row owns the bookmarks. Lock it before merging entries
    # so concurrent tabs cannot discard already completed pages.
    row = db.query(NotesStudyDay).filter_by(id=row.id).populate_existing().with_for_update().one()
    lesson = deepcopy(row.lesson)
    task = next((task for task in lesson["tasks"] if task["skill_id"] == skill), None)
    pages = task.get("page_ids", []) if task else []
    if page_id not in pages or not set(completed) <= set(pages):
        raise ValueError("Reading progress must refer to pages in this daily lesson")
    if not navigation_id or sequence is None:
        raise ValueError("Missing notes navigation sequence")
    entry = lesson.setdefault("reader", {}).setdefault(skill, {})
    if entry.get("navigation_id") != navigation_id or sequence > entry.get("sequence", -1):
        entry.update(page=page_id, navigation_id=navigation_id, sequence=sequence)
    previously_completed = set(entry.get("completed", []))
    newly_completed = set(completed) - previously_completed
    entry["completed"] = [page for page in pages if page in previously_completed or page in newly_completed]
    row.lesson = lesson
    for finished in newly_completed:
        _insert_once(db, NotesStudyEvent(
            id=digest([row.user_id, row.curriculum_key, row.unit_id, skill, finished, "page_read"]),
            user_id=row.user_id, curriculum_key=row.curriculum_key, unit_id=row.unit_id, skill_id=skill,
            study_date=row.study_date, kind="page_read", item_id=finished,
        ))
    return {"saved": True}


def _check_key(row, task):
    return digest([row.user_id, row.curriculum_key, row.unit_id, task["skill_id"], row.study_date, task["check"]["id"]])


def _feedback(event, item):
    return {"correct": event.correct, "assisted": event.assisted, "explanation": item["answer"]}


def record_daily_event(db, user_id, day_id, *, kind, skill_id=None, item_id=None, answer=None, assisted=False,
                       seconds=0, page_id=None, completed_page_ids=(), navigation_id=None, sequence=None):
    row = db.get(NotesStudyDay, day_id)
    if not row or row.user_id != user_id:
        raise LookupError("Daily notes could not be found")
    today = study_date(row.lesson.get("zone"))
    if not (today - timedelta(days=1) <= row.study_date <= today):
        raise ValueError("Open today’s notes to continue")
    scope = dict(user_id=user_id, curriculum_key=row.curriculum_key, unit_id=row.unit_id, study_date=row.study_date)
    if kind == "time":
        if not seconds:
            raise ValueError("A study interval must contain active time")
        # Duplicate delivery and simultaneous tabs may only claim one pulse
        # for any 20-second wall clock bucket and learner.
        bucket = int(datetime.now(timezone.utc).timestamp()) // 20
        event = NotesStudyEvent(id=digest([user_id, "pulse", bucket]), **scope, skill_id="", kind="time",
                                item_id="", seconds=min(seconds, 20))
        _insert_once(db, event)
        return {"saved": True}
    if kind == "position":
        return _save_position(db, row, skill_id, page_id, completed_page_ids, navigation_id, sequence)
    if kind == "read":
        if not any(task["skill_id"] == skill_id for task in row.lesson["tasks"]):
            raise ValueError("This section is outside the daily lesson")
        event = NotesStudyEvent(id=_read_key(row, skill_id), **scope, skill_id=skill_id, kind="read")
        _insert_once(db, event)
        return {"saved": True}
    task = next((task for task in row.lesson["tasks"] if task["skill_id"] == skill_id
                 and task.get("check") and task["check"]["id"] == item_id), None)
    if not task:
        raise ValueError("This check is outside the daily lesson")
    item = task["check"]
    event_id = _check_key(row, task)
    prior = db.get(NotesStudyEvent, event_id)
    if prior:
        return {"saved": True, "feedback": _feedback(prior, item)}
    if item["kind"] == "self_check":
        correct = None
    else:
        if not answer or not answer.strip():
            raise ValueError("Enter an answer before checking")
        correct = deterministic_grade(answer, item)
        if correct is None:
            # Only reads have occurred on this request. Release the database
            # connection while the reviewer works on the snapshot.
            db.rollback()
            correct = review_answer(answer, item, user_id)
    event = _insert_once(db, NotesStudyEvent(id=event_id, **scope, skill_id=skill_id, kind=item["kind"],
                                            item_id=item_id, correct=correct, assisted=assisted))
    return {"saved": True, "feedback": _feedback(event, item)}


def record_planning_check(db, user_id, curriculum, unit, questions, correct, zone):
    """Accept existing server-graded checks only when exactly one skill is assessed."""
    skills = unit.get("ncert_subtopics") or []
    # Mixed or partially correct checks are insufficient to pin a skill.
    if len(skills) != 1 or len(questions) < 2 or correct not in {0, len(questions)}:
        return
    skill = skills[0]["id"]
    today = study_date(zone)
    item = digest(sorted(q["question"].strip().casefold() for q in questions))
    event = NotesStudyEvent(
        id=digest([user_id, curriculum, unit["id"], skill, item, today]), user_id=user_id,
        curriculum_key=curriculum, unit_id=unit["id"], study_date=today, skill_id=skill,
        item_id=item, kind="core", correct=bool(correct),
    )
    _insert_once(db, event)
