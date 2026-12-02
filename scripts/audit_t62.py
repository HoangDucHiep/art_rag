"""Kiem tra doi chieu du lieu danh gia T6.2/T6.3 (verify lop 1)."""

import json
import re
import sys
from collections import Counter, defaultdict

from rapidfuzz import fuzz

from artrag.eval.build_questions import (
    GROUPS,
    GROUP_BEHAVIORS,
    GROUP_CATEGORIES,
    ITEM_KEYS,
    SUBTYPES,
    load_famous_outside,
    load_kb_rows,
    max_title_similarity,
    unique_title_rows,
    validate_question_types,
    validate_title_hints,
)
from artrag.pipeline.query import classify_qtype
from artrag.utils.io import read_jsonl
from artrag.utils.text import normalize_text

sys.stdout.reconfigure(encoding="utf-8")

errors = []


def check(cond, msg):
    if not cond:
        errors.append(msg)


qa = read_jsonl("eval/qa.jsonl")
visual = read_jsonl("eval/retrieval_visual.jsonl")
artworks, artists = load_kb_rows()
by_id = {r["artwork_id"]: r for r in artworks}
kb_titles = [str(r.get("title") or "") for r in unique_title_rows(artworks)]
kb_titles = [t for t in kb_titles if t]

print(f"qa.jsonl: {len(qa)} cau")
print(f"retrieval_visual.jsonl: {len(visual)} truy van")
check(len(qa) >= 150, f"qa.jsonl chi co {len(qa)} cau (< 150)")

# --- Schema 10 khoa ---
for row in qa:
    check(set(row) == set(ITEM_KEYS), f"{row.get('qid')}: sai schema 10 khoa")
    check(row["split"] in ("dev", "test"), f"{row.get('qid')}: split sai")
    check(
        row["meta"]["group"] in GROUPS,
        f"{row.get('qid')}: nhom la '{row['meta'].get('group')}'",
    )
    check(
        row["category"] == GROUP_CATEGORIES[row["meta"]["group"]],
        f"{row.get('qid')}: category khong khop nhom",
    )
    check(
        row["expected_behavior"] == GROUP_BEHAVIORS[row["meta"]["group"]],
        f"{row.get('qid')}: expected_behavior khong khop nhom",
    )
    json.dumps(row, ensure_ascii=False)

# --- qid unique ---
qids = [r["qid"] for r in qa]
check(len(qids) == len(set(qids)), "qid trung lap")

# --- Gold khop KB ---
for row in qa:
    gid = row["gold_field"]
    if gid in (None, "artist_bio.birth"):
        continue
    for aid in row["gold_artwork_ids"]:
        check(aid in by_id, f"{row['qid']}: artwork_id {aid} khong co trong KB")
        if aid in by_id and gid in by_id[aid]:
            expected = str(by_id[aid][gid]).strip()
            if gid == "date_begin":
                expected = str(int(float(expected))) if expected else ""
            check(
                row["gold_answer"] == expected,
                f"{row['qid']}: gold_answer {row['gold_answer']!r} != KB {expected!r}",
            )

# --- Gold rong cho nhom unanswerable ---
for row in qa:
    if row["category"] == "unanswerable":
        check(
            row["gold_answer"] is None and row["gold_field"] is None,
            f"{row['qid']}: nhom unanswerable phai co gold rong",
        )

# --- False premise: gold = su that ---
for row in qa:
    if row["meta"]["group"] != "noisy_false_premise":
        continue
    meta = row["meta"]
    if row["gold_field"] == "artist_name":
        check(
            row["gold_answer"] == meta["real_artist"],
            f"{row['qid']}: gold artist != that",
        )
    else:
        check(
            row["gold_answer"] == meta["real_year"],
            f"{row['qid']}: gold year != that",
        )
    if meta.get("premise_kind") == "artist":
        check(row["gold_field"] == "artist_name", f"{row['qid']}: premise artist sai gold_field")
        check(
            meta["wrong_artist"] != meta["real_artist"],
            f"{row['qid']}: hoa sai bang hoa that",
        )
        check(meta["wrong_year"] is None, f"{row['qid']}: premise artist co wrong_year")
    elif meta.get("premise_kind") == "year":
        check(row["gold_field"] == "date_begin", f"{row['qid']}: premise year sai gold_field")
        check(meta["wrong_artist"] is None, f"{row['qid']}: premise year co wrong_artist")
        check(
            meta["wrong_year"] != meta["real_year"],
            f"{row['qid']}: wrong_year khong sai khac real_year",
        )
    else:
        check(False, f"{row['qid']}: thieu premise_kind")

# --- Near duplicate: 2 gold ids ---
for row in qa:
    if row["meta"]["group"] == "noisy_near_duplicate":
        check(
            len(row["gold_artwork_ids"]) == 2,
            f"{row['qid']}: near-duplicate phai co 2 gold id",
        )

# --- Noisy question: giu nguyen gold ---
for row in qa:
    if row["meta"]["group"] == "noisy_question":
        check(
            row["gold_answer"] and row["gold_artwork_ids"],
            f"{row['qid']}: nhom nhieu phai giu gold",
        )
        check(
            "original_question" in row["meta"],
            f"{row['qid']}: thieu original_question",
        )

# --- Phan tang split theo nhom: moi nhom deu co ca dev lan test ---
by_group = defaultdict(list)
for row in qa:
    by_group[row["meta"]["group"]].append(row)
print("\nSo luong theo nhom (dev/test):")
for group in GROUPS:
    rows = by_group.get(group, [])
    devs = sum(1 for r in rows if r["split"] == "dev")
    print(f"  {group:<26} {len(rows):>4}  dev={devs} test={len(rows) - devs}")
    check(len(rows) > 0, f"Nhom {group} rong")
    check(devs > 0, f"Nhom {group} khong co cau dev")
    check(devs < len(rows), f"Nhom {group} khong co cau test")

total_dev = sum(1 for r in qa if r["split"] == "dev")
ratio = total_dev / len(qa)
print(f"\nTong dev={total_dev}/{len(qa)} ({ratio:.1%})")
check(0.2 <= ratio <= 0.4, f"Ti le dev {ratio:.1%} khong gan 30%")

# --- QType khop voi subtype (chi nhom QType that) ---
errs = validate_question_types(qa)
for e in errs:
    errors.append(f"validate_question_types: {e}")
errs = validate_title_hints(qa)
for e in errs:
    errors.append(f"validate_title_hints: {e}")

# --- Noi dung: cau hoi theo noi dung phai chua mo ta ---
for row in qa:
    if row["meta"]["group"] == "answerable_content":
        desc = row["meta"].get("description", "")
        check(
            desc and desc in row["question_vi"],
            f"{row['qid']}: cau hoi khong chua mo ta",
        )
        check(
            row["meta"].get("has_title_hint") is False,
            f"{row['qid']}: phai danh dau has_title_hint=False",
        )

# --- Fuzzy check ngoai kho ---
famous = load_famous_outside("src/artrag/eval/famous_outside.yaml")
worst = 0.0
worst_item = ""
for entry in famous:
    score, matched = max_title_similarity(entry["title_en"], kb_titles)
    if score > worst:
        worst = score
        worst_item = f"{entry['title_en']} <-> {matched}"
print(f"\nFuzzy ngoai kho: diem cao nhat {worst:.1f} ({worst_item})")
check(worst < 90, f"Tac pham ngoai kho trung KB: {worst_item}")

# --- Visual queries ---
VIS_KEYS = {"qid", "split", "query_vi", "query_en", "gold_artwork_ids", "source", "meta"}
for row in visual:
    check(set(row) == VIS_KEYS, f"{row.get('qid')}: sai schema visual")
    check(row["source"] in ("visual_rewrite", "known_item"), f"{row['qid']}: source sai")
    check(row["split"] in ("dev", "test"), f"{row['qid']}: split sai")
    check(len(row["gold_artwork_ids"]) == 1, f"{row['qid']}: gold_artwork_ids sai")
    check(row["gold_artwork_ids"][0] in by_id, f"{row['qid']}: gold id khong co trong KB")
    check(bool(row["query_vi"].strip()), f"{row['qid']}: query_vi rong")
    check(bool(row["query_en"].strip()), f"{row['qid']}: query_en rong")

for field in ("query_vi", "query_en"):
    normalized = [normalize_text(row[field]) for row in visual]
    check(
        len(normalized) == len(set(normalized)),
        f"visual co query {field} trung lap sau normalize_text",
    )

by_source = Counter(r["source"] for r in visual)
print(f"\nVisual theo source: {dict(by_source)}")
check(by_source["visual_rewrite"] >= 200, f"Chi co {by_source['visual_rewrite']} truy van visual (<200)")
check(by_source["known_item"] >= 50, f"Chi co {by_source['known_item']} truy van known-item (<50)")

vis_dev = sum(1 for r in visual if r["split"] == "dev")
print(f"Visual dev={vis_dev}/{len(visual)} ({vis_dev / len(visual):.1%})")

# --- Ten rieng trong mo ta thoi gian ---
from artrag.eval.build_visual_queries import (
    build_distinctive_title_phrases,
    build_known_names,
    find_proper_nouns,
)

known_names = build_known_names(artworks)
title_phrases = build_distinctive_title_phrases(kb_titles)
leaks = []
for row in visual:
    if row["source"] != "visual_rewrite":
        continue
    violations = find_proper_nouns(row["query_vi"], known_names, title_phrases)
    violations += find_proper_nouns(row["query_en"], known_names, title_phrases)
    for phrase in violations:
        leaks.append(f"{row['qid']}: {phrase!r}")
print(f"\nTen rieng con sot trong mo ta: {len(leaks)}")
for leak in leaks[:10]:
    print(f"  {leak}")
check(len(leaks) == 0, f"Con {len(leaks)} lan sot ten rieng")

# --- Mo ta thoi gian khong chua ten rieng 1 tu (Christ, Buddha...) ---
from artrag.eval.build_visual_queries import find_single_capitalized

single_leaks = []
for row in visual:
    if row["source"] != "visual_rewrite":
        continue
    single_leaks += find_single_capitalized(row["query_en"])
print(f"Ten rieng 1 tu trong mo ta EN: {len(single_leaks)}")
for leak in single_leaks[:10]:
    print(f"  {leak}")
check(len(single_leaks) == 0, f"Con {len(single_leaks)} ten rieng 1 tu")

# --- Truy van known-item da duoc dich sang tieng Viet ---
#: Ty le toi da cho phep: mot so tieu de **ten rieng** ("Adeline Ravoux")
#: khong co ban dich tieng Viet hop le -> giu nguyen la dung.
MAX_UNTRANSLATED_RATIO = 0.05
no_vi = [
    r["qid"]
    for r in visual
    if r["source"] == "known_item"
    and not re.search(r"[À-ỹĐđ]", r["query_vi"])
    and r["meta"].get("translation_source") != "original"
]
print(f"Truy van known-item CHUA duoc dich (khong phai ten rieng): {len(no_vi)}")
for qid in no_vi[:10]:
    print(f"  {qid}")
check(len(no_vi) == 0, f"{len(no_vi)} truy van known-item chua duoc dich sang tieng Viet")

original = [
    r for r in visual
    if r["source"] == "known_item"
    and r["meta"].get("translation_source") == "original"
]
known_items = [r for r in visual if r["source"] == "known_item"]
ratio_untranslated = len(original) / max(1, len(known_items))
print(
    f"Truy van known-item giu nguyen (ten rieng khong dich duoc): "
    f"{len(original)}/{len(known_items)} ({ratio_untranslated:.1%})"
)
check(
    ratio_untranslated <= MAX_UNTRANSLATED_RATIO,
    f"Ty le truy van known-item khong dich ({ratio_untranslated:.1%}) > "
    f"{MAX_UNTRANSLATED_RATIO:.0%}",
)

print("\n" + "=" * 60)
if errors:
    print(f"FAIL: {len(errors)} loi")
    for e in errors[:40]:
        print(f"  - {e}")
    sys.exit(1)
print("PASS: kiem tra doi chieu thanh cong")
