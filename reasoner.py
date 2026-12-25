"""Uncertainty-aware reasoning layer. Educational demo, NOT an agricultural diagnosis.
Likelihood ratios (LR) are hand-assigned illustrative weights, not measured values."""
import math

LABELS = ["healthy", "Early_blight", "Late_blight", "Septoria_leaf_spot"]
H, E, L, S = LABELS

# id: (observation, {label: LR when observed}, explanation)
KNOWLEDGE = {
 "R01": ("target_rings",    {E: 6.0, L: .5, S: .5, H: .1}, "concentric rings suggest early blight"),
 "R02": ("yellow_halo",     {E: 2.0, S: 1.8, H: .3},       "yellow halo fits early blight or septoria"),
 "R03": ("lower_leaves",    {E: 1.8, S: 1.8, H: .6},       "symptoms starting on lower leaves"),
 "R04": ("water_soaked",    {L: 6.0, E: .4, S: .4, H: .1}, "water-soaked patches suggest late blight"),
 "R05": ("white_mould",     {L: 8.0, E: .3, S: .3, H: .1}, "pale mould underneath suggests late blight"),
 "R06": ("small_spots",     {S: 6.0, E: .7, L: .4, H: .1}, "many small round spots suggest septoria"),
 "R07": ("dark_dots",       {S: 5.0, E: .5, L: .5, H: .2}, "dark dots in pale centres suggest septoria"),
 "R08": ("no_lesions",      {H: 6.0, E: .2, L: .2, S: .2}, "no lesions supports healthy"),
 "R09": ("cool_wet",        {L: 2.5, H: .8},               "cool wet weather favours late blight"),
 "R10": ("warm_humid",      {E: 1.5, S: 1.5},              "warm humid weather favours fungal leaf spots"),
 "R11": ("rapid_spread",    {L: 3.0, H: .2},               "very fast spread suggests late blight"),
}
# Meta-knowledge: how far each source is trusted, and when to hold back.
RELIABILITY = {"expert": 1.0, "grower": 0.7, "unsure": 0.3}            # R12
MODEL_WEIGHT, POOR_IMAGE_WEIGHT = 0.8, 0.25                            # R13
LIKELY, TENTATIVE, MARGIN = 0.75, 0.55, 0.25                           # R14
# R15 conflict, R16 missing evidence, R17 unsupported crop, R18 human review

def normalise(logs):
    top = max(logs.values())
    exp = {k: math.exp(v - top) for k, v in logs.items()}
    return {k: v / sum(exp.values()) for k, v in exp.items()}

def assess(model_probs=None, observations=None, source="grower", crop="tomato", image_issues=()):
    """observations: {name: True / False / None}. None means unknown."""
    if crop.lower() != "tomato":
        return {"status": "ABSTAIN", "leading": None, "scores": {}, "evidence": [],
                "requests": ["Use a tool or expert that covers this crop"],
                "review": ["R17: crop is outside the knowledge base"]}
    obs = {k: v for k, v in (observations or {}).items() if v is not None}
    weight = RELIABILITY[source]
    logs, field, evidence = dict.fromkeys(LABELS, 0.0), dict.fromkeys(LABELS, 0.0), []
    if model_probs:
        w = POOR_IMAGE_WEIGHT if image_issues else MODEL_WEIGHT
        for k in LABELS:
            logs[k] += w * math.log(max(model_probs.get(k, 0), 0.01))
        best = max(model_probs, key=model_probs.get)
        evidence.append(("R13", "image model", w, f"{best} {model_probs[best]:.0%}"))
    for rid, (name, lrs, why) in KNOWLEDGE.items():
        if obs.get(name):  # an absent or unknown sign adds nothing
            for k in LABELS:
                delta = weight * math.log(lrs.get(k, 1.0))
                logs[k] += delta
                field[k] += delta
            evidence.append((rid, name, weight, why))
    scores = normalise(logs)
    ranked = sorted(scores, key=scores.get, reverse=True)
    lead, gap = ranked[0], scores[ranked[0]] - scores[ranked[1]]

    requests, review, conflict = [], [], []
    used = any(obs.values())
    if obs.get("no_lesions") and any(v for k, v in obs.items()
                                     if k not in ("no_lesions", "cool_wet", "warm_humid")):
        conflict.append("'no lesions' contradicts a reported symptom")
    signs = [{max(l, key=l.get)} for n, l, _ in KNOWLEDGE.values()
             if obs.get(n) and max(l.values()) >= 5]
    if len(set().union(*signs)) > 1:
        conflict.append("strong signs point to different labels")
    if model_probs and used:
        m, f = max(model_probs, key=model_probs.get), max(field, key=field.get)
        if model_probs[m] >= 0.5 and field[f] - field[m] > 1.0:
            conflict.append(f"image suggests {m}, observations suggest {f}")

    if not model_probs and not used:
        status, lead = "INSUFFICIENT", None
    elif conflict:
        status = "CONFLICTING"
    elif scores[lead] >= LIKELY and gap >= MARGIN and model_probs and used and not image_issues:
        status = "LIKELY"
    elif scores[lead] >= TENTATIVE and gap >= MARGIN:
        status = "TENTATIVE"
    else:
        status = "INSUFFICIENT"

    if image_issues: requests.append("Retake the photo (" + ", ".join(image_issues) + ")")
    if not model_probs: requests.append("Add a clear leaf photo")
    if status != "LIKELY":
        missing = [n for n, l, _ in KNOWLEDGE.values()
                   if n not in (observations or {}) or observations[n] is None]
        key = [n for n in ("target_rings", "water_soaked", "small_spots", "white_mould",
                           "dark_dots", "no_lesions") if n in missing]
        if key: requests.append("Check and report: " + ", ".join(key[:3]))
    review += ["R15: " + c for c in conflict]
    if status == "INSUFFICIENT": review.append("R16: evidence too weak for a conclusion")
    if lead == L and scores[L] >= 0.3: review.append("R18: possible late blight can spread fast")
    return {"status": status, "leading": lead, "scores": scores, "evidence": evidence,
            "requests": requests, "review": review}

def report(r):
    out = [f"STATUS : {r['status']}   leading label: {r['leading'] or 'none'}"]
    if r["scores"]:
        out.append("SCORES : " + ", ".join(f"{k} {v:.0%}" for k, v in
                   sorted(r["scores"].items(), key=lambda x: -x[1])))
    out.append("EVIDENCE TABLE (rule | evidence | weight | meaning)")
    out += [f"  {a} | {b:<14} | {c:.2f} | {d}" for a, b, c, d in r["evidence"]] or ["  (none)"]
    out += ["NEXT   : " + x for x in r["requests"]]
    out += ["HUMAN REVIEW: " + x for x in r["review"]]
    out.append("Note: educational demo, not an agricultural diagnosis. Scores are not calibrated.")
    return "\n".join(out)
