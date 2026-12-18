"""Retrieve mapped NCERT sections for adaptive Study Lab notes."""
from __future__ import annotations
import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path
from models import ContentConcept
from services.notes_scope_service import identity, published_chapter
from services.notes_formula_values import formula_blocks

ROOT = Path(__file__).resolve().parents[1]


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,default=str).encode()).hexdigest()


@lru_cache(maxsize=1)
def _chemistry_checks():
    return json.loads((ROOT / "data/notes/daily_chemistry_checks.json").read_text(encoding="utf-8"))


def _reviewed_checks(skill, source_pages):
    return [
        {"question": question, "answer": answer, "accepted_answers": accepted, "evidence_kind": kind,
         "source_section_ids": [skill], "source_pages": source_pages}
        for kind, (question, accepted, answer) in zip(
            ("core", "application", "recall"), _chemistry_checks().get(skill, [])
        )
    ]


def _page_practice(page, blocks):
    """A reviewed question uses complete answer lines already taught on this page."""
    practice = page.get("practice")
    if not isinstance(practice, list):
        return []
    questions = []
    for item in practice:
        question = item.get("question") if isinstance(item, dict) else None
        evidence = item.get("evidence") if isinstance(item, dict) else None
        if not isinstance(question, str) or not question.strip() or "\ufffd" in question:
            continue
        if item.get("difficulty") not in ("foundation", "application", "challenge") or not isinstance(evidence, list) or not evidence:
            continue
        if any(not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(blocks) for index in evidence):
            continue
        if any(blocks[index]["kind"] in {"misconception", "practice"} for index in evidence):
            continue
        questions.append({"question": question, "answer": "\n\n".join(blocks[index]["text"] for index in dict.fromkeys(evidence)),
                          "difficulty": item["difficulty"], "derivation": "reviewed_practice",
                          "source_section_ids": page["source_section_ids"]})
    return questions


def _sentences(text):
    return [p.strip() for p in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9])|\n\s*\n',text) if p.strip()]


def _normalized(text):
    return re.sub(r'\s+',' ',text.translate(str.maketrans('₀₁₂₃₄₅₆₇₈₉','0123456789')).replace('−','-')).strip().lower()


def _is_worked_solution(text):
    """Recognize source steps, without inventing a solution for a question."""
    if not isinstance(text,str) or not re.search(r'=|\\(?:d?frac)\b',text):
        return False
    if not re.search(r'\b(?:given|solution|solve|calculate|substitut\w*|use)\b',text,re.I):
        return False
    chains=re.findall(r'=([^=,.;\n]{1,160})=',text)
    has_chain=any(not re.search(r'\b(?:and|where|with|given|find)\b',part,re.I) for part in chains)
    return bool(has_chain or
                re.search(r'\b(?:giving|therefore|hence|answer|result|roots? (?:are|is))\b',text,re.I))


def _reviewed_sections(db, curriculum, unit, missing):
    """Reuse reviewed teaching content only if its source AND mapping still match."""
    from services.teacher_notes_service import (
        _load_lesson, _source_pages, _verify_source, formative_checks, teacher_curricula, worked_practice,
    )
    original = next((c for c in teacher_curricula() if c['curriculum_key'] == curriculum['curriculum_key']),None)
    if not original:
        return []
    old_unit = next((u for u in original['units'] if u['id'] == unit['id']),None)
    if not old_unit or {s['id'] for s in old_unit['ncert_subtopics']} != {s['id'] for s in unit['ncert_subtopics']}:
        return []
    row = published_chapter(db,curriculum)
    expected = original['source']['sha256'].lower()
    if row and (row.published_source_hash or row.source_hash or '').lower() != expected:
        return []
    _verify_source(original['source']['path'],expected)
    lesson = _load_lesson(unit['id'])
    practice = worked_practice(unit["id"])
    practice_by_page = {}
    for mode, example in practice.get("examples", {}).items():
        practice_by_page.setdefault(example["page_id"], {})[mode] = example
    formative_by_page = {}
    for mode, item in formative_checks(unit["id"]).items():
        formative_by_page.setdefault(item["page_id"], {})[mode] = item
    pages = [page for page in lesson['pages'] if set(page['source_section_ids']) <= missing]
    checks_by_page = {}
    for skill in (subtopic['id'] for subtopic in old_unit['ncert_subtopics'] if subtopic['id'] in missing):
        # Prefer a page devoted to this subtopic. Some sections share every
        # teaching page, so use the tightest mapped page and retain exact skill
        # attribution on the questions and their own NCERT page range.
        page = min((page for page in pages if skill in page['source_section_ids']),
                   key=lambda page: len(page['source_section_ids']), default=None)
        if page:
            checks_by_page.setdefault(page['id'], []).extend(_reviewed_checks(skill, _source_pages(old_unit,[skill])))
    sections = []
    for page in pages:
        ids = page['source_section_ids']
        blocks = page['blocks']
        format_hint = page.get('teaching_format', 'guided_lesson')
        sections.append({'id':'reviewed-ncert:'+page['id'],'title':page['title'],
            'text':'\n\n'.join(b['text'] for b in blocks), 'blocks':blocks,
            'questions':_page_practice(page, blocks) + ([q for q in lesson.get('questions', [])
                if set(q['source_section_ids']) <= set(ids)] if page['page_number'] == len(lesson['pages']) else []),
            'transition':page.get('transition'),
            **{k: page[k] for k in ('objective', 'objectives', 'flow') if k in page},
            "mode_practice": practice_by_page.get(page["id"], {}),
            "formative_checks": formative_by_page.get(page["id"], {}),
            "recap_points": practice.get("recap") if page["id"] == lesson["pages"][-1]["id"] else None,
            'daily_checks':checks_by_page.get(page['id'], []),
            'subtopic_ids':ids,'source_pages':_source_pages(old_unit,ids),'source_type':'NCERT',
            'teaching_format':format_hint,'source_document':{'title':curriculum['chapter_title'],'sha256':expected,'role':'NCERT'},
            'derivation':'reviewed_teacher_explanation'})
    return sections


def _pdf_section(curriculum, unit, subtopic):
    source = curriculum.get('source') or {}
    if source.get('type') != 'pdf' or not re.fullmatch(r'\d+(?:\.\d+)+',subtopic):
        return []
    path = (ROOT / source['path']).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file():
        return []
    from services.teacher_notes_service import _verify_source
    from Logic.tools.knowledge_search import _cached_planning_pdf_pages
    _verify_source(source['path'],source['sha256'])
    mapped = next(s for s in unit['ncert_subtopics'] if s['id'] == subtopic)
    refs = [s for s in unit.get('ncert_sections',[]) if s['id'] == mapped['section_id'] and s.get('pages')]
    allowed = {p for s in refs for p in range(s['pages']['start'],s['pages']['end']+1)}
    if unit.get('source_segments'):
        allowed &= {s['page'] for s in unit['source_segments']}
    pages = [(n,t) for n,t in _cached_planning_pdf_pages(str(path),source['sha256']) if n in allowed]
    joined = '\n'.join(t for _,t in pages)
    start = re.search(r'(?im)^\s*'+re.escape(subtopic)+r'\s+[A-Za-z]',joined)
    if not start:
        return []
    next_heading = re.search(r'(?m)^\s*\d+(?:\.\d+)+\s+[A-Za-z]',joined[start.end():])
    text = joined[start.start():start.end()+next_heading.start() if next_heading else len(joined)].strip()
    if not text:
        return []
    return [{'id':'ncert-section:'+subtopic,'title':mapped['title'],'text':text,'subtopic_ids':[subtopic],
             'source_pages':sorted(allowed),'source_type':'NCERT','teaching_format':'concept',
             'source_document':{'title':curriculum['chapter_title'],'sha256':source['sha256'],'role':'NCERT'}}]


def ncert_sections(db, curriculum, unit, missing):
    """Called only for uncovered IDs; no chapter-wide retrieval/embedding request."""
    sections = _reviewed_sections(db,curriculum,unit,missing)
    covered = {sid for section in sections for sid in section['subtopic_ids']}
    row, concepts = None, None
    for gap in [s['id'] for s in unit['ncert_subtopics'] if s['id'] in missing-covered]:
        exact = _pdf_section(curriculum,unit,gap)
        if exact:
            sections.extend(exact)
            continue
        row = row or published_chapter(db,curriculum)
        if not row:
            continue
        # Published subtopic IDs reference approved source concepts, not
        # neighbouring physical pages. Keep that exact binding for new subjects.
        if concepts is None:
            concepts = db.query(ContentConcept).filter_by(chapter_id=row.id).order_by(ContentConcept.id).all()
        matched = [c for c in concepts if identity(gap) in {identity(c.concept_id),*(identity(a) for a in (c.raw_json or {}).get('source_concept_ids',[]))}]
        if len(matched) != 1:
            continue
        concept = matched[0]
        daily_checks = (concept.raw_json or {}).get('note_checks')
        blocks = []
        seen = set()
        def add(kind,text,level='essential'):
            if not isinstance(text,str) or not text.strip() or _normalized(text) in seen:
                return
            if kind in {'example','explanation'} and _is_worked_solution(text):
                kind='worked_example'
            seen.add(_normalized(text)); blocks.append({'kind':kind,'text':text.strip(),'level':level})
        add('definition',concept.definition)
        for text in (concept.core_explanation or '').split('\n\n'):
            add('explanation',text)
        # Prerequisites can also be internal concept IDs. Only teach actual prose.
        for text in concept.prerequisites or []:
            if isinstance(text, str) and len(text.split()) >= 4 and text.strip().endswith('.'):
                add('prerequisite', text, 'foundation')
        # Start with the source's simple illustration. A calculation must wait
        # for the relationship, symbols and conditions used to solve it.
        examples = concept.examples or []
        if examples and isinstance(examples[0], str) and not _is_worked_solution(examples[0]) and not concept.formulas:
            add('example', examples[0])
            examples = examples[1:]
        for text in concept.key_points or []: add('explanation',text)
        for text in concept.properties or []: add('classification',text)
        for supplied in concept.formulas or []:
            for part in formula_blocks(supplied): add(part['kind'],part['text'])
        for text in examples: add('example',text)
        for text in concept.applications or []: add('example',text)
        for text in concept.common_mistakes or []:
            add('misconception',text if isinstance(text,str) else ' '.join(str(v) for v in text.values() if isinstance(v,str)))
        if blocks:
            sections.append({'id':'ncert-concept:'+concept.concept_id,'title':concept.title,'text':'\n\n'.join(b['text'] for b in blocks),
                'objective':next(iter(concept.learning_objectives or []), None),
                'blocks':blocks,'source_type':'NCERT','subtopic_ids':[gap],
                'daily_checks':[q for q in daily_checks if isinstance(q,dict)] if isinstance(daily_checks,list) else [],
                'source_pages':concept.source_pages or [],
                'teaching_format':'numerical' if any(b['kind']=='worked_example' for b in blocks) else 'concept',
                'source_document':{'id':row.id,'title':row.chapter_name,'sha256':row.published_source_hash or row.source_hash,'role':'NCERT'},
                'derivation':'approved_section_index'})
    return sections


def retrieve_material(db, curriculum, unit, requested_subtopic_ids=None):
    allowed = {s['id'] for s in unit['ncert_subtopics']}
    requested = allowed if requested_subtopic_ids is None else set(requested_subtopic_ids)
    if not requested or not requested <= allowed:
        raise ValueError('Requested material is outside the selected mapped subtopics')
    sections = ncert_sections(db, curriculum, unit, requested)
    covered = {sid for section in sections for sid in section['subtopic_ids']}
    if not covered <= requested:
        raise ValueError('NCERT material crossed the requested subtopics')
    teaching_sections = [{k: v for k, v in s.items() if k != 'daily_checks'} for s in sections]
    fingerprint = digest({'requested': sorted(requested), 'sections': teaching_sections, 'unit': unit['id']})
    return {'curriculum': curriculum, 'unit': unit, 'sections': sections, 'conflicts': [],
            'missing_subtopics': sorted(requested - covered), 'source_fingerprint': fingerprint,
            'reviewed_checks_only': str(curriculum.get("subject", "")).casefold() == "chemistry"}
