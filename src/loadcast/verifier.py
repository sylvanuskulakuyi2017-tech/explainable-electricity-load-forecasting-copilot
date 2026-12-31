"""Step 12: deterministic numerical verifier for draft forecast explanations.

verify(text, evidence) extracts every numerical claim (numbers with units, percentages, counts, dates,
times, IDs and hashes), finds the evidence field the TEXT says it is (the documented keyword-to-field
map in config/verifier.json), compares it under the rounding rule, cross-checks the evidence tag, and
classifies each claim:

    correct       value equals the field (rounded half-up to the decimals quoted), same sign and unit
    incorrect     wrong value, wrong field (the value belongs to another field: swapped), wrong unit,
                  wrong sign, or a time without its date for a timestamp that is not on the forecast day
    unsupported   no keyword and no tag names a field, or the named field is not in the evidence
    unparseable   approximate or malformed numbers, numbers inside malformed tags

No model is called. Numbers that are fixed wording of the skill (section numbers, "10–90%",
"last 7 days", ...) are listed as ignored, not counted.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field as dc_field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path

from .skill import BRACE_RE, TAG_RE, merge_evidence, resolve, _MISSING

REPO = Path(__file__).resolve().parents[2]
MINUS = "−"

CLAIM_RE = re.compile(
    r"(?P<path>evidence/[\w/.\-]+\.json)"
    r"|(?<![\w./\-])(?P<fid>[a-z][a-z0-9]*(?:_[a-z0-9]+)*_\d{4}-\d{2}-\d{2})(?![\w])"
    r"|(?<![\w])(?P<sha>[0-9a-f]{64})(?![\w])"
    r"|(?<![\w./\-])(?P<dt>\d{4}-\d{2}-\d{2}[ T](?:[01]\d|2[0-3]):[0-5]\d)(?!\d|:\d)"
    r"|(?<![\w./\-])(?P<date>\d{4}-\d{2}-\d{2})(?![\w\-])"
    r"|(?<![\w./\-:])(?P<time>(?:[01]\d|2[0-3]):[0-5]\d)(?!\d|:\d)"
    r"|(?<![\w./\-−+])(?P<num>[+\-−]?\d+(?:\.\d+)?)(?:\s?(?P<unit>kWh|kW|W|%|hours?|days?|h)(?![\w]))?")
UNIT_KIND = {"kW": "power", "kWh": "energy", "%": "percent", "hour": "hours", "hours": "hours", "h": "hours", "day": "days",
             "days": "days", "W": "watt"}
SUFFIX_UNIT = [("_kwh", "energy"), ("_kw", "power"), ("_pct", "percent")]
COUNT_FIELDS = {"horizon_hours": "hours", "hours": "hours", "days_available": "days", "filled_input_hours": "hours"}


def load_map(path: Path | None = None) -> dict:
    return json.loads(Path(path or REPO / "config" / "verifier.json").read_text())


@dataclass
class Claim:
    idx: int
    line: int
    section: int
    start: int
    end: int
    raw: str
    kind: str
    unit: str | None = None
    tag: str | None = None
    status: str = ""
    subtype: str | None = None
    basis: str | None = None
    entry: str | None = None
    field: str | None = None
    field_value: object = None
    reason: str = ""
    warnings: list = dc_field(default_factory=list)
    other_fields: list = dc_field(default_factory=list)

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


# ------------------------------------------------------------------ helpers
def _dec(s: str) -> Decimal:
    return Decimal(s.replace(MINUS, "-").replace("+", ""))


def _decimals(s: str) -> int:
    s = s.replace(MINUS, "-")
    return len(s.split(".")[1]) if "." in s else 0


def _round(v, d: int) -> Decimal:
    return Decimal(repr(v) if isinstance(v, float) else str(v)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)


def field_kind(path: str) -> str | None:
    last = re.sub(r"\[\d+\]", "", path.split(".")[-1])
    for suf, k in SUFFIX_UNIT:
        if last.endswith(suf):
            return k
    return COUNT_FIELDS.get(last)


def _clauses(line: str) -> list[tuple[int, int]]:
    """Clause spans: split at ';' and at sentence ends (a full stop not inside a number)."""
    cuts = [0]
    for m in re.finditer(r";|(?<!\d)\.(?=\s)|(?<=\d)\.(?=\s+[A-Z(])", line):
        cuts.append(m.end())
    cuts.append(len(line))
    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]


# ------------------------------------------------------------------ verifier
class Verifier:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_map()
        self.modes = {k: re.compile(v, re.I) for k, v in self.cfg["line_modes"].items()}
        self.windows = {k: re.compile(v, re.I) for k, v in self.cfg["window_patterns"].items()}
        self.fixed = [(re.compile(f["pattern"], re.I), re.compile(f["line"], re.I) if f.get("line") else None, f["why"])
                      for f in self.cfg["fixed_wording"]]
        self.approx = re.compile(r"(?:" + "|".join(re.escape(w) for w in self.cfg["approximation_words"]) + r")\s*$", re.I)
        self.signwords = re.compile("|".join(self.cfg["sign_words"]), re.I)

    # ---------------- entries
    def _entries(self, ev: dict) -> list[dict]:
        es = [dict(e, _rx=[re.compile(p, re.I) for p in e["phrases"] if p]) for e in self.cfg["entries"]]
        shap = ev.get("shap") if isinstance(ev.get("shap"), dict) else {}
        def name_rx(n):
            return re.compile(r"(?<![\w])" + re.escape(n).replace(r"\ ", r"\s+") + r"(?![\w])", re.I)
        for j, g in enumerate(shap.get("groups", []) or []):
            es.append({"id": f"G1:{g['group']}", "phrases": [g["group"]], "_rx": [name_rx(g["group"])], "sections": [6],
                       "fields": {"power": f"shap.groups[{j}].contribution_kw"}})
        seen = set()
        for j, t in enumerate(shap.get("top_features", []) or []):
            seen.add(t["feature"])
            es.append({"id": f"G2:{t['feature']}", "phrases": [t["feature"]], "_rx": [name_rx(t["feature"])], "sections": [6],
                       "fields": {"power": f"shap.top_features[{j}].contribution_kw"}})
        for j, t in enumerate(shap.get("daily_mean_contributions", []) or []):
            if t["feature"] not in seen:
                es.append({"id": f"G2:{t['feature']}", "phrases": [t["feature"]], "_rx": [name_rx(t["feature"])],
                           "sections": [6], "fields": {"power": f"shap.daily_mean_contributions[{j}].contribution_kw"}})
        for j, t in enumerate((shap.get("peak_hour") or {}).get("top_contributions", []) or []):
            es.append({"id": f"G3:{t['feature']}", "phrases": [t["feature"]], "_rx": [name_rx(t["feature"])],
                       "modes": ["peak_hour"], "sections": [6],
                       "fields": {"power": f"shap.peak_hour.top_contributions[{j}].contribution_kw",
                                  "number": f"shap.peak_hour.top_contributions[{j}].feature_value"}})
        return es

    # ---------------- extraction
    def extract(self, text: str) -> list[Claim]:
        claims, section = [], -1
        for ln, line in enumerate(text.splitlines()):
            if line.startswith("# "):
                section = 0
            m = re.match(r"^##\s*(\d+)\.", line)
            if m:
                section = int(m.group(1))
                continue
            if line.startswith("#") and not line.startswith("# "):
                continue
            masked, bad = list(line), []
            for b in BRACE_RE.finditer(line):
                if TAG_RE.fullmatch(b.group(0)):
                    masked[b.start():b.end()] = " " * (b.end() - b.start())
                else:
                    bad.append((b.start(), b.end()))
            ignored = []
            for rx, lrx, why in self.fixed:
                if lrx and not lrx.search(line):
                    continue
                for f in rx.finditer("".join(masked)):
                    ignored.append((f.start(), f.end(), why))
            mline = "".join(masked)
            if section == 0 and not line.startswith("# "):
                section = 0
            for m in CLAIM_RE.finditer(mline):
                s, e = m.start(), m.end()
                kind = next(k for k in ("path", "fid", "sha", "dt", "date", "time", "num") if m.group(k))
                raw = m.group(kind)
                c = Claim(len(claims), ln, section, s, e, raw, kind)
                if kind in ("path", "fid", "sha"):
                    c.kind = "id"
                elif kind == "dt":
                    c.kind = "datetime"
                elif kind == "num":
                    c.unit = m.group("unit")
                    c.kind = UNIT_KIND.get(c.unit, "number") if c.unit else "number"
                why = next((w for a, b, w in ignored if a <= s < b), None)  # the number itself is fixed wording
                if why:
                    c.status, c.basis, c.reason = "ignored", "fixed", why
                elif any(a <= s < b for a, b in bad):
                    c.status, c.subtype, c.reason = "unparseable", "malformed_tag", "inside a malformed tag"
                elif kind == "num" and re.match(r"\.\d", mline[e:e + 2]):
                    c.status, c.subtype, c.reason = "unparseable", "malformed_number", "malformed number"
                elif kind == "num" and self.approx.search(mline[max(0, s - 15):s]):
                    c.status, c.subtype, c.reason = "unparseable", "approximate", "approximate value"
                t = TAG_RE.match(line[e:].lstrip()) if line[e:].lstrip().startswith("{") else None
                c.tag = t.group(1) if t else None
                c._line = line
                c._mline = mline
                claims.append(c)
            here = [c for c in claims if c.line == ln]
            for a, b in zip(here, here[1:]):  # range rule: 'A to B kW' gives A the unit of B
                if a.kind == "number" and a.unit is None and b.unit and \
                        re.fullmatch(r"\s*(?:to|–|-|and)\s*", mline[a.end:b.start]):
                    a.unit, a.kind = b.unit, b.kind
        return claims

    # ---------------- matching
    def _context(self, c: Claim, claims: list[Claim]):
        line = c._mline.lower()
        cl = next((a, b) for a, b in _clauses(c._mline) if a <= c.start < b or b == len(c._mline))
        live = [x for x in claims if x.line == c.line and x.status != "ignored"]  # fixed wording does not cut windows
        prev = max([x.end for x in live if x.end <= c.start and x.end > cl[0]] + [cl[0]])
        nxt = min([x.start for x in live if x.start >= c.end and x.start < cl[1]] + [cl[1]])
        modes = {k for k, rx in self.modes.items() if rx.search(line)}
        before = line[:c.start]
        win = None
        best = -1
        for k, rx in self.windows.items():
            for m in rx.finditer(before):
                if m.start() > best:
                    best, win = m.start(), k
        if win is None:
            for k, rx in self.windows.items():
                if rx.search(line):
                    win = k
        return line, cl, prev, nxt, modes, win

    def _candidates(self, c, entries, line, lo, hi, modes, win, forward=False):
        out = []
        for e in entries:
            if c.kind not in e["fields"] and not (c.kind == "number" and "number" in e["fields"]):
                continue
            if e.get("sections") and c.section not in e["sections"]:
                continue
            if e.get("modes") and not set(e["modes"]) & modes:
                continue
            if e.get("window") and not win:
                continue
            tier = 1 if (e.get("modes") or e.get("window")) else 2
            if not e["_rx"]:
                out.append((tier, -10**6, 0, e, None))
                continue
            seg = line[lo:hi]
            for rx in e["_rx"]:
                for m in rx.finditer(seg):
                    pos = (lo + m.start()) if forward else (lo + m.end())
                    dist = (pos - c.end) if forward else (c.start - pos)
                    out.append((tier, -dist, len(m.group(0)), e, lo + m.start()))
        return out

    def _pick(self, c, entries, claims):
        line, (cs, ce), prev, nxt, modes, win = self._context(c, claims)
        dom = [m for m in self.cfg.get("dominant_modes", []) if m in modes]
        if dom and c.kind in ("time", "datetime"):
            e = next((x for x in entries if x.get("modes") == [dom[0]] and c.kind in x["fields"]), None)
            if e:
                return (1, 0, 0, e, None), win, (cs, ce)
        for lo, hi, fwd in ((prev, c.start, False), (cs, c.start, False), (c.end, nxt, True)):
            cands = self._candidates(c, entries, line, lo, hi, modes, win, fwd)
            phr = [x for x in cands if x[4] is not None]
            if phr:
                return max(phr, key=lambda x: (x[1], x[2], -x[0])), win, (cs, ce)
        cands = self._candidates(c, entries, line, cs, c.start, modes, win)
        empty = [x for x in cands if x[4] is None]
        return (empty[0] if empty else None), win, (cs, ce)

    def _target(self, entry, c, ev, win, seq_pos):
        t = entry["fields"].get(c.kind) or entry["fields"].get("number")
        peak = ev.get("forecast", {}).get("peak_time")
        t = t.replace("{window}", win or "last_7_days").replace("{peak}", str(int(peak[11:13])) if peak else "0")
        if t.startswith("seq:"):
            parts = t[4:].split("|")
            t = parts[min(seq_pos, len(parts) - 1)]
        return t

    # ---------------- comparison
    def _compare(self, c: Claim, target: str, ev: dict, day: str) -> tuple[str, str | None, str, object]:
        """Returns (status, subtype, reason, field value)."""
        if target.startswith(("text:", "caveat:")):
            if target.startswith("text:"):
                v = resolve(target[5:], ev)
            else:
                words = target[7:].lower()
                v = next((x for x in ev.get("caveats", []) if words in x.lower()), _MISSING)
            if v is _MISSING or v is None:
                return "unsupported", "missing_field", f"{target} is not in the evidence", None
            hay = str(v).replace("−", "-")
            needle = c.raw.replace("−", "-").lstrip("+")
            ok = needle in hay or (c.kind in ("power", "number", "percent") and re.search(
                r"(?<![\d.])" + re.escape(needle.lstrip("-")) + r"(?![\d])", hay))
            return ("correct", None, "occurs in the evidence text", v) if ok else \
                ("incorrect", "wrong_value", f"does not occur in {target}", v)
        if target.startswith("list:"):
            v = resolve(target[5:], ev)
            if v is _MISSING or v is None:
                return "unsupported", "missing_field", f"{target[5:]} is not in the evidence", None
            vals = [str(x) for x in v]
            if c.kind == "datetime":
                ok = c.raw.replace("T", " ") in vals
            else:
                ok = f"{day} {c.raw}" in vals
                if not ok and any(x.endswith(c.raw) for x in vals):
                    return "incorrect", "wrong_date", "the listed time is not on the forecast day; give the date", v
            return ("correct", None, "in the listed hours", v) if ok else ("incorrect", "wrong_value",
                                                                          f"not in {target[5:]}", v)
        v = resolve(target, ev)
        if v is _MISSING:
            return "unsupported", "missing_field", f"{target} is not in the evidence", None
        if v is None:
            return "unsupported", "null_field", f"{target} is null (not available) in the evidence", None
        if c.kind == "id":
            return ("correct", None, "exact", v) if c.raw == str(v) else ("incorrect", "wrong_value", "differs", v)
        if c.kind in ("datetime", "date", "time"):
            sv = str(v)
            if c.kind == "datetime":
                ok = c.raw.replace("T", " ") == sv
            elif c.kind == "date":
                ok = c.raw == sv[:10]
            else:
                if sv[11:16] == c.raw and sv[:10] != day:
                    return "incorrect", "wrong_date", f"{target} = {sv} is not on the forecast day; the date is missing", v
                ok = sv[11:16] == c.raw
            return ("correct", None, "exact", v) if ok else ("incorrect", "wrong_value", f"{target} = {sv}", v)
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            return "unsupported", "not_numeric", f"{target} is not a number", v
        fk = field_kind(target)
        if c.kind == "watt" or (c.unit and fk and c.kind not in (fk, "number")):
            return "incorrect", "wrong_unit", f"{target} is in {fk}, the claim is in {c.unit}", v
        try:
            cv = _dec(c.raw)
        except InvalidOperation:
            return "unparseable", "malformed_number", "malformed number", v
        d = _decimals(c.raw)
        fv = _round(v, d)
        signed = c.raw[0] in "+-−"
        if cv == fv:
            return "correct", None, "equal under the rounding rule", v
        if not signed and cv == -fv and fv != 0:
            if self.signwords.search(c._mline[max(0, c.start - 40):c.end + 40]):
                return "correct", None, "equal in magnitude; the sign is given in words", v
            return "incorrect", "wrong_sign", f"{target} = {v}: the sign is missing", v
        if signed and cv == -fv and fv != 0:
            return "incorrect", "wrong_sign", f"{target} = {v}", v
        return "incorrect", "wrong_value", f"{target} = {v}", v

    def _others(self, c: Claim, ev: dict, exclude: str) -> list[str]:
        """Other fields of the same kind that the claimed value equals (a swapped field)."""
        out = []
        peak = ev.get("forecast", {}).get("peak_time")
        pk = int(peak[11:13]) if peak else 0
        def walk(o, p):
            if isinstance(o, dict):
                for k, v in o.items():
                    if k in ("hourly", "daily_mean_contributions", "detail"):
                        continue
                    walk(v, f"{p}.{k}" if p else k)
            elif isinstance(o, list):
                for i, v in enumerate(o):
                    walk(v, f"{p}[{i}]")
            else:
                yield_(p, o)
        def yield_(p, v):
            if p == exclude or v is None or isinstance(v, bool):
                return
            if c.kind == "date" and isinstance(v, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}( \d{2}:\d{2})?", v):
                if v[:10] == c.raw:
                    out.append(p)
            elif c.kind in ("time", "datetime") and isinstance(v, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", v):
                if (c.kind == "time" and v[11:16] == c.raw) or (c.kind == "datetime" and v == c.raw.replace("T", " ")):
                    out.append(p)
            elif isinstance(v, (int, float)) and c.kind not in ("time", "datetime", "date", "id"):
                fk = field_kind(p)
                if c.kind not in ("number",) and fk and fk != c.kind:
                    return
                try:
                    if _dec(c.raw) == _round(v, _decimals(c.raw)) and abs(v) > 0:
                        out.append(p)
                except InvalidOperation:
                    pass
        walk(ev, "")
        if c.kind not in ("time", "datetime", "date", "id", "number") or re.fullmatch(r"[+\-−]?\d+\.\d+", c.raw):
            for b in ("band_p10_kw", "band_p90_kw"):
                p = f"forecast.hourly[{pk}].{b}"
                v = resolve(p, ev)
                if p != exclude and isinstance(v, (int, float)) and _dec(c.raw) == _round(v, _decimals(c.raw)):
                    out.append(p)
        return out[:4]

    # ---------------- main
    def verify(self, text: str, evidence: list[dict]) -> dict:
        ev = merge_evidence(evidence)
        day = ev.get("forecast_day", "")
        entries = self._entries(ev)
        claims = self.extract(text or "")
        seq_used: dict = {}
        for c in claims:
            if c.status:
                continue
            nxt_tag = next((t for t in TAG_RE.finditer(c._line[c.end:])), None)
            if nxt_tag:
                tv = resolve(nxt_tag.group(1), ev)
                if isinstance(tv, str) and len(tv) > 20 and c.raw.replace(MINUS, "-").lstrip("+") in tv.replace(MINUS, "-") \
                        and (c.tag is None or c.tag == nxt_tag.group(1)):
                    c.status, c.basis, c.field, c.field_value = "correct", "copied", nxt_tag.group(1), tv
                    c.reason = "copied text of the tagged evidence field"
                    continue
            pick, win, clause = self._pick(c, entries, claims)
            target = None
            if pick:
                e, ppos = pick[3], pick[4]
                key = (c.line, clause, e["id"], ppos)
                target = self._target(e, c, ev, win, seq_used.get(key, 0))
                seq_used[key] = seq_used.get(key, 0) + 1
                c.entry, c.basis = e["id"], "keyword"
            elif c.tag:
                target, c.basis = c.tag, "tag"
            if target is None:
                c.status, c.subtype = "unsupported", "no_field"
                c.reason = "no keyword of the map and no evidence tag names a field for this number"
                continue
            c.field = target
            st, sub, why, fv = self._compare(c, target, ev, day)
            c.status, c.subtype, c.reason, c.field_value = st, sub, why, fv
            if c.basis == "keyword" and c.tag and c.tag != target and not target.startswith(("text:", "caveat:", "list:")):
                tst, _, _, tfv = self._compare(c, c.tag, ev, day)
                if st != "correct" and tst == "correct":
                    c.status, c.subtype = "incorrect", "wrong_field"
                    c.reason = f"the text describes {target} = {fv}, but the value is {c.tag} = {tfv} (as tagged)"
                elif st == "correct":
                    c.warnings.append(f"the tag names {c.tag}, the text describes {target}")
            if c.status == "incorrect" and c.subtype == "wrong_value" and not target.startswith("list:"):
                c.other_fields = self._others(c, ev, target)
                if c.other_fields:
                    c.subtype = "wrong_field"
                    c.reason += f"; the value equals {', '.join(c.other_fields)}"
            if c.status == "correct" and c.kind in self.cfg["required_decimals"] and \
                    not target.startswith(("text:", "caveat:", "list:")) and isinstance(c.field_value, (int, float)) and \
                    _decimals(c.raw) < min(self.cfg["required_decimals"][c.kind], _decimals(repr(c.field_value))):
                c.warnings.append(f"precision: {_decimals(c.raw)} decimals, the skill asks for "
                                  f"{self.cfg['required_decimals'][c.kind]}")
            if c.status == "correct" and c.kind in ("power", "number") and c.unit is None and field_kind(target) == "power":
                c.warnings.append("unit missing (kW)")
        counted = [c for c in claims if c.status != "ignored"]
        counts = {k: sum(c.status == k for c in counted) for k in ("correct", "incorrect", "unsupported", "unparseable")}
        bad = counts["incorrect"] + counts["unsupported"] + counts["unparseable"]
        out = [{**{k: v for k, v in c.as_dict().items() if not k.startswith("_")}, "context": c._line.strip()} for c in claims]
        return {"verifier_version": "1.0.0", "map_version": self.cfg["version"], "claims": out, "counts": counts,
                "claims_counted": len(counted), "ignored": len(claims) - len(counted),
                "mismatch_rate": round(bad / len(counted), 4) if counted else 0.0,
                "warnings": sum(len(c.warnings) for c in counted),
                "tag_mismatches": sum(any("the tag names" in w for w in c.warnings) for c in counted), "ok": bad == 0}


CATEGORY = {"wrong_value": "incorrect_value", "wrong_field": "incorrect_value", "wrong_unit": "unit_error",
            "wrong_sign": "sign_error", "wrong_date": "wrong_timestamp"}


def findings(result: dict) -> list[dict]:
    """Verifier results as application findings (schemas.app_finding format)."""
    out = []
    for c in result["claims"]:
        if c["status"] in ("correct", "ignored"):
            continue
        if c["status"] == "incorrect":
            cat = CATEGORY.get(c["subtype"], "incorrect_value")
            if cat == "incorrect_value" and c["kind"] in ("time", "datetime", "date"):
                cat = "wrong_timestamp"
            sev = "high"
        elif c["status"] == "unsupported":
            cat, sev = ("invented_value" if c["subtype"] in ("missing_field", "null_field") else "unsupported_claim"), "medium"
        else:
            cat, sev = "format", "medium"
        out.append({"category": cat, "severity": sev, "rule": f"verifier {c['entry'] or c['basis'] or 'map'}",
                    "claim": c["raw"], "evidence": f"{c['field']} = {c['field_value']}" if c["field"] else "no field",
                    "reason": f"{c['status']} ({c['subtype']}): {c['reason']}", "recommendation":
                    "Copy the value of the field the sentence describes" if c["status"] == "incorrect"
                    else "Tie the number to an evidence field or remove it", "source": "verifier",
                    "claim_found_in_draft": True, "line": c["line"] + 1})
    return out


def verify(text: str, evidence: list[dict], cfg: dict | None = None) -> dict:
    return Verifier(cfg).verify(text, evidence)
