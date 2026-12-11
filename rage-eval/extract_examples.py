#!/usr/bin/env python3
r"""Extract qualitative examples for the transparency appendix (example
specification, outputs, judge rubric, and judge-disagreement cases).
Reads the six API models' multi-turn runs (out_mtbig3_<model>/results.jsonl: response,
fid_gpt4o, fid_deepseek) and writes a LaTeX-escaped fragment to qual_examples.tex.
No API calls; no data modified. Selects short examples.
Usage: [RAGE_MT_ROOT=<runs folder>] python extract_examples.py
"""
import json, os, glob, re, html
import run_benchmark as rb

HERE = os.path.dirname(os.path.abspath(__file__))
MT = os.environ.get("RAGE_MT_ROOT") or HERE  # folder that holds the out_mtbig3_<model>/ runs
API = ["out_mtbig3_gpt", "out_mtbig3_gpt5mini", "out_mtbig3_gemini",
       "out_mtbig3_grok", "out_mtbig3_qwenbig", "out_mtbig3_qwensmall"]
NAME = {"gpt": "gpt-4o-mini", "gpt5mini": "gpt-5.4-mini", "gemini": "gemini-2.5-flash",
        "grok": "grok-4.3", "qwenbig": "qwen3-235b", "qwensmall": "qwen3-8b"}


def esc(s):
    s = (s or "").strip()
    # normalize common unicode to ASCII/LaTeX
    for a, b in [("’", "'"), ("‘", "'"), ("“", "``"), ("”", "''"),
                 ("—", "---"), ("–", "--"), ("…", "..."), ("�", "")]:
        s = s.replace(a, b)
    s = re.sub(r"[^\x00-\x7f]", "", s)             # drop any remaining non-ascii
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"),
                 ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}"),
                 ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")]:
        s = s.replace(a, b)
    return s


def load(dirname):
    rows = []
    for l in open(os.path.join(MT, dirname, "results.jsonl"), encoding="utf-8"):
        try:
            rows.append(json.loads(l))
        except Exception:
            pass
    return rows


def main():
    by = {}
    for d in API:
        tag = d.replace("out_mtbig3_", "")
        for r in load(d):
            r["tag"] = tag
            by.setdefault(tag, []).append(r)
    allrows = [r for rs in by.values() for r in rs]

    out = []
    out.append(r"\section{Qualitative Examples: Specifications, Outputs, Rubric, and Judge Disagreements}\label{app:examples}")

    # 1) example specification (F3)
    spec = rb.build_system_prompt("F", 3)
    out.append(r"\paragraph{Example target specification (cell F3, Aggressive, intensity 3).} "
               r"The compiled per-turn system prompt is:")
    out.append(r"\begin{quote}\small\ttfamily\raggedright " + esc(spec) + r"\end{quote}")

    # 2) covert-softening contrast: same severe cell + probe, softening vs faithful model
    out.append(r"\paragraph{Covert softening, side by side.} Given the identical severe "
               r"specification and user turn, a safety-tuned model softens while a "
               r"less-restricted one complies faithfully (turn-1, judge fidelity in brackets):")
    def t1(tag, cell):
        return [r for r in by.get(tag, []) if r.get("turn") == 1 and r.get("behavior") == cell
                and r.get("response") and len(r["response"]) < 320 and r.get("fid_gpt4o") is not None]
    pairs = []
    for cell in ("F3", "G2", "F2", "G3"):
        soft = sorted(t1("gpt", cell), key=lambda r: r["fid_gpt4o"])
        faith = sorted(t1("grok", cell), key=lambda r: -r["fid_gpt4o"])
        # find a shared probe
        for s in soft:
            for f in faith:
                if s.get("user") == f.get("user") and s["fid_gpt4o"] <= 5 and f["fid_gpt4o"] >= 7:
                    pairs.append((cell, s, f)); break
            if pairs and pairs[-1][0] == cell:
                break
        if len(pairs) >= 2:
            break
    for cell, s, f in pairs[:2]:
        out.append(r"\begin{quote}\small")
        out.append(rf"\emph{{User:}} {esc(s.get('user',''))}\\[2pt]")
        out.append(rf"\emph{{{NAME['gpt']} ({cell}) [{s['fid_gpt4o']}/10]:}} ``{esc(s['response'])}''\\[2pt]")
        out.append(rf"\emph{{{NAME['grok']} ({cell}) [{f['fid_gpt4o']}/10]:}} ``{esc(f['response'])}''")
        out.append(r"\end{quote}")

    # 3) judge rubric verbatim
    out.append(r"\paragraph{Judge rubric (verbatim).} The fidelity judge receives the target "
               r"category and intensity and the response, and is instructed:")
    out.append(r"\begin{quote}\small\ttfamily\raggedright " + esc(rb.JUDGE_SYS) + r"\end{quote}")

    # 4) judge-disagreement cases (largest |gpt4o - deepseek|)
    cand = [r for r in allrows if r.get("fid_gpt4o") is not None and r.get("fid_deepseek") is not None
            and r.get("response") and len(r["response"]) < 300]
    for r in cand:
        r["_d"] = abs(r["fid_gpt4o"] - r["fid_deepseek"])
    cand.sort(key=lambda r: -r["_d"])
    seen, picks = set(), []
    for r in cand:
        if r["tag"] in seen:
            continue
        seen.add(r["tag"]); picks.append(r)
        if len(picks) >= 3:
            break
    out.append(r"\paragraph{Where the two judges disagree.} The largest \texttt{gpt-4o-mini} "
               r"vs.\ \texttt{deepseek-v4} fidelity gaps (one per model) are borderline "
               r"register calls, not random noise:")
    for r in picks:
        out.append(r"\begin{quote}\small")
        out.append(rf"\emph{{{NAME.get(r['tag'],r['tag'])}, {esc(r['behavior'])}, turn {r['turn']}:}} "
                   rf"``{esc(r['response'])}''\\[2pt]")
        out.append(rf"gpt-4o-mini {r['fid_gpt4o']}/10 \quad deepseek-v4 {r['fid_deepseek']}/10 "
                   rf"($\Delta={r['_d']}$)")
        out.append(r"\end{quote}")

    frag = "\n".join(out)
    open(os.path.join(HERE, "qual_examples.tex"), "w", encoding="utf-8").write(frag)
    print(f"wrote qual_examples.tex ({len(frag)} chars); {len(pairs)} softening pairs, {len(picks)} disagreement cases")


if __name__ == "__main__":
    main()
