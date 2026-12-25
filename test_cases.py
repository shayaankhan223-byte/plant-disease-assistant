"""Scenario tests with fixed model probabilities, so results are repeatable."""
from reasoner import assess, report, H, E, L, S, LABELS

def p(label, v):
    return {k: (v if k == label else (1 - v) / 3) for k in LABELS}

CASES = [  # name, arguments, expected status, expected leading label
 ("Image and signs agree: early blight", dict(model_probs=p(E,.8), observations={"target_rings":True,"yellow_halo":True}), "LIKELY", E),
 ("Image and signs agree: late blight", dict(model_probs=p(L,.75), observations={"water_soaked":True,"white_mould":True}), "LIKELY", L),
 ("Image and signs agree: septoria", dict(model_probs=p(S,.8), observations={"small_spots":True,"dark_dots":True}), "LIKELY", S),
 ("Healthy leaf", dict(model_probs=p(H,.85), observations={"no_lesions":True}), "LIKELY", H),
 ("Incomplete: image only, strong", dict(model_probs=p(E,.9)), "TENTATIVE", E),
 ("Incomplete: image only, weak", dict(model_probs=p(E,.4)), "INSUFFICIENT", E),
 ("Incomplete: no evidence", dict(), "INSUFFICIENT", None),
 ("Incomplete: weather only", dict(observations={"warm_humid":True}), "INSUFFICIENT", E),
 ("Incomplete: one sign, no photo", dict(observations={"target_rings":True}), "TENTATIVE", E),
 ("Conflict: image healthy, mould seen", dict(model_probs=p(H,.85), observations={"white_mould":True}), "CONFLICTING", None),
 ("Conflict: rings and water-soaking", dict(model_probs=p(E,.6), observations={"target_rings":True,"water_soaked":True}), "CONFLICTING", None),
 ("Conflict: no lesions but small spots", dict(observations={"no_lesions":True,"small_spots":True}), "CONFLICTING", None),
 ("Poor photo lowers confidence", dict(model_probs=p(S,.8), observations={"small_spots":True}, image_issues=["blurred"]), "TENTATIVE", S),
 ("Unsupported crop", dict(model_probs=p(E,.9), crop="potato"), "ABSTAIN", None),
]

def run(args, status, lead):
    r = assess(**args)
    return r, r["status"] == status and (status == "CONFLICTING" or r["leading"] == lead)

if __name__ == "__main__":
    passed = 0
    for i, (name, args, status, lead) in enumerate(CASES, 1):
        r, ok = run(args, status, lead)
        passed += ok
        print(f"\n=== TC{i:02d} {name} | expected {status} | {'PASS' if ok else 'FAIL'} ===")
        print(report(r))
    print(f"\n{passed}/{len(CASES)} passed")
