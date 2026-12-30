# MAPG-Bench v2 (Dec 2026)

150 distinct queries: `main/` (147 rows) and `occlusion/` (12 episodes, 6 queries, 3 of them also in main).

Changes from v1:
- "between" split merged into main.
- Unqualified left/right means the viewer's left/right. The original left/right labels (object frame) are kept
  with wording that states the perspective of a person using the object ("..., for a person sitting on it"),
  or with the word mirrored; the second annotator's goals are added as separate items (item_source pink/blue).
- Query text and predicate-column fixes; misplaced goals corrected; two new anchors (dishwasher, chair).
- New queries written in the scene (item_source new): on/in, object parts, between + distance, vague distance.
- `anchors_json` lists every object a query names (all "between" queries); `ref_pos_*` is the point the distance
  is measured from when it is a part of the object (the foot of the bed, a seat, the end of a sofa).
- `score_3d = 1`: the goal's height matters (above/below, on/in); evaluate.py scores these in 3D.

Columns added to v1: item_id, item_source, source_split, source_row, rel_group, classes (F functional,
P projective, T topological, at the goal relation), frame_wording, score_3d, anchors_json, ref_pos_x/y/z, item_note.
Built by analysis/human/build_augmented.py (paper repo) from the annotation files.
Known gaps: new7 and new8 record only one of their named objects.
