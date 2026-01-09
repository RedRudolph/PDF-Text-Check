import base64
import io
import re
import statistics
import zlib
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import streamlit as st
from pdfminer.high_level import extract_text as pdfminer_extract_text
from pypdf import PdfReader

# -----------------------------
# Artefakt-Kategorien (technisch, nicht "KI-spezifisch")
# -----------------------------
ZERO_WIDTH = {
    "\u200b": "U+200B ZERO WIDTH SPACE",
    "\u200c": "U+200C ZERO WIDTH NON-JOINER",
    "\u200d": "U+200D ZERO WIDTH JOINER",
    "\ufeff": "U+FEFF ZERO WIDTH NO-BREAK SPACE / BOM",
    "\u2060": "U+2060 WORD JOINER",
}

ODD_SPACES = {
    "\u00a0": "U+00A0 NO-BREAK SPACE",
    "\u202f": "U+202F NARROW NO-BREAK SPACE",
    "\u2009": "U+2009 THIN SPACE",
    "\u200a": "U+200A HAIR SPACE",
    "\u2002": "U+2002 EN SPACE",
    "\u2003": "U+2003 EM SPACE",
    "\u2007": "U+2007 FIGURE SPACE",
    "\u2008": "U+2008 PUNCTUATION SPACE",
}

BIDI_CONTROLS = {
    "\u202a": "U+202A LRE",
    "\u202b": "U+202B RLE",
    "\u202c": "U+202C PDF",
    "\u202d": "U+202D LRO",
    "\u202e": "U+202E RLO",
    "\u2066": "U+2066 LRI",
    "\u2067": "U+2067 RLI",
    "\u2068": "U+2068 FSI",
    "\u2069": "U+2069 PDI",
}

CONTROL_CHARS_PATTERN = re.compile(r"[\u0000-\u001f\u007f]")  # ASCII control chars

# Zitationsmuster (heuristisch)
RE_CIT_NUM = re.compile(r"\[(\d{1,4})\]")  # [12]
RE_CIT_NUM_RANGE = re.compile(r"\[(\d{1,4})\s*-\s*(\d{1,4})\]")  # [12-15]
RE_CIT_AUTHOR_YEAR = re.compile(r"\(([^()]{2,60}?),\s*(19|20)\d{2}[a-z]?\)")  # (Müller, 2021)
RE_DOI = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Z0-9]+\b", re.IGNORECASE)
RE_URL = re.compile(r"\bhttps?://[^\s<>]+", re.IGNORECASE)

RE_WORD = re.compile(r"\b\w+\b", re.UNICODE)
RE_SENT_SPLIT = re.compile(r"[.!?]+")


@dataclass
class PageAnalysis:
    page_index: int
    chars: int
    words: int
    anomalies_zero_width: int
    anomalies_odd_spaces: int
    anomalies_bidi: int
    anomalies_controls: int
    doi_count: int
    url_count: int


@dataclass
class PdfExtraction:
    text: str
    page_texts: List[str]
    metadata: Dict[str, str]
    pages: int
    extracted_ok: bool
    extraction_note: str
    extraction_method: str


def _pypdf_extract(pdf_bytes: bytes) -> Tuple[List[str], Dict[str, str]]:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    meta = {}
    if reader.metadata:
        for k, v in reader.metadata.items():
            meta[str(k).lstrip("/")] = str(v)
    page_texts = []
    for p in reader.pages:
        try:
            page_texts.append(p.extract_text() or "")
        except Exception:
            page_texts.append("")
    return page_texts, meta


def _pdfminer_extract(pdf_bytes: bytes) -> str:
    return pdfminer_extract_text(io.BytesIO(pdf_bytes)) or ""


def extract_pdf_text(pdf_bytes: bytes) -> PdfExtraction:
    pypdf_pages, meta, pypdf_text, pypdf_err = [], {}, "", ""
    try:
        pypdf_pages, meta = _pypdf_extract(pdf_bytes)
        pypdf_text = "\n".join(pypdf_pages).strip()
    except Exception as e:
        pypdf_err = str(e)

    miner_text, miner_err = "", ""
    try:
        miner_text = _pdfminer_extract(pdf_bytes).strip()
    except Exception as e:
        miner_err = str(e)

    chosen_text = pypdf_text
    chosen_pages = pypdf_pages
    method = "pypdf"
    notes = []

    if len(miner_text) > len(pypdf_text) * 1.20 and len(miner_text) > 500:
        chosen_text = miner_text
        chosen_pages = pypdf_pages if pypdf_pages else [miner_text]
        method = "pdfminer (Text) + pypdf (Seiten-Heuristik)"
        notes.append("pdfminer liefert deutlich mehr Text; Seitenzuordnung bleibt heuristisch.")

    if not chosen_text:
        msg = "Kein Text extrahiert (Scan ohne Textlayer oder Extraktion blockiert)."
        if pypdf_err:
            msg += f" pypdf Fehler: {pypdf_err}."
        if miner_err:
            msg += f" pdfminer Fehler: {miner_err}."
        return PdfExtraction(
            text="",
            page_texts=[],
            metadata=meta,
            pages=0,
            extracted_ok=False,
            extraction_note=msg,
            extraction_method=method,
        )

    if len(chosen_text) < 300:
        notes.append("Sehr wenig Text extrahiert (Scan/Encoding/Subsetting möglich).")

    pages = len(pypdf_pages) if pypdf_pages else (len(chosen_pages) if chosen_pages else 1)
    return PdfExtraction(
        text=chosen_text,
        page_texts=chosen_pages,
        metadata=meta,
        pages=pages,
        extracted_ok=True,
        extraction_note=" ".join(notes) if notes else "Text extrahiert.",
        extraction_method=method,
    )


def count_named_chars(text: str, mapping: Dict[str, str]) -> Dict[str, int]:
    c = Counter(text)
    out = {}
    for ch, name in mapping.items():
        if c.get(ch, 0) > 0:
            out[name] = c[ch]
    return dict(sorted(out.items(), key=lambda x: x[1], reverse=True))


def find_control_chars(text: str) -> Dict[str, int]:
    matches = CONTROL_CHARS_PATTERN.findall(text)
    if not matches:
        return {}
    c = Counter(matches)
    labels = {"\n": "LF (\\n)", "\r": "CR (\\r)", "\t": "TAB (\\t)"}
    out = {}
    for ch, n in c.items():
        out[labels.get(ch, f"U+{ord(ch):04X} CONTROL")] = n
    return dict(sorted(out.items(), key=lambda x: x[1], reverse=True))


def sample_contexts(text: str, chars: List[str], window: int = 25, max_hits: int = 10) -> List[str]:
    if not text or not chars:
        return []
    hits = []
    char_set = set(chars)
    idxs = []
    for i, ch in enumerate(text):
        if ch in char_set:
            idxs.append(i)
            if len(idxs) >= max_hits:
                break
    for i in idxs:
        a = max(0, i - window)
        b = min(len(text), i + window)
        snippet = text[a:b].replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r")
        pos = i - a
        marked = snippet[:pos] + "⟦" + snippet[pos:pos+1] + "⟧" + snippet[pos+1:]
        hits.append(marked)
    return hits


def basic_text_metrics(text: str) -> Dict[str, float]:
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    words = RE_WORD.findall(t)
    word_count = len(words)
    char_count = len(t)

    sentences = [s.strip() for s in RE_SENT_SPLIT.split(t) if s.strip()]
    sent_count = len(sentences)

    sent_lens = []
    for s in sentences:
        ws = RE_WORD.findall(s)
        if ws:
            sent_lens.append(len(ws))

    avg_sent = float(statistics.mean(sent_lens)) if sent_lens else 0.0
    std_sent = float(statistics.pstdev(sent_lens)) if len(sent_lens) > 1 else 0.0

    lower_words = [w.lower() for w in words]
    unique_words = len(set(lower_words))
    ttr = (unique_words / word_count) if word_count else 0.0

    tri = []
    for i in range(max(0, len(lower_words) - 2)):
        tri.append((lower_words[i], lower_words[i + 1], lower_words[i + 2]))
    tri_c = Counter(tri)
    top_tri = tri_c.most_common(1)[0][1] if tri_c else 0
    tri_ratio = (top_tri / len(tri)) if tri else 0.0

    comp_ratio = 0.0
    if char_count > 0:
        comp = zlib.compress(t.encode("utf-8", errors="ignore"))
        comp_ratio = len(comp) / char_count

    return {
        "chars": float(char_count),
        "words": float(word_count),
        "sentences": float(sent_count),
        "avg_sentence_len_words": avg_sent,
        "std_sentence_len_words": std_sent,
        "type_token_ratio": float(ttr),
        "top_trigram_ratio": float(tri_ratio),
        "compression_ratio": float(comp_ratio),
    }


def german_readability_approx(text: str) -> Dict[str, float]:
    words = RE_WORD.findall(text)
    sentences = [s.strip() for s in RE_SENT_SPLIT.split(text) if s.strip()]
    wps = (len(words) / len(sentences)) if sentences else 0.0
    cpw = (sum(len(w) for w in words) / len(words)) if words else 0.0
    return {"words_per_sentence": float(wps), "chars_per_word": float(cpw)}


def analyze_pages(page_texts: List[str]) -> List[PageAnalysis]:
    analyses = []
    for i, t in enumerate(page_texts):
        chars = len(t)
        words = len(RE_WORD.findall(t))
        zw = sum(t.count(ch) for ch in ZERO_WIDTH.keys())
        odd = sum(t.count(ch) for ch in ODD_SPACES.keys())
        bidi = sum(t.count(ch) for ch in BIDI_CONTROLS.keys())
        ctrl = len(CONTROL_CHARS_PATTERN.findall(t))
        doi = len(RE_DOI.findall(t))
        url = len(RE_URL.findall(t))
        analyses.append(PageAnalysis(
            page_index=i + 1,
            chars=chars,
            words=words,
            anomalies_zero_width=zw,
            anomalies_odd_spaces=odd,
            anomalies_bidi=bidi,
            anomalies_controls=ctrl,
            doi_count=doi,
            url_count=url
        ))
    return analyses


def citation_checks(text: str) -> Dict[str, object]:
    nums = [int(x) for x in RE_CIT_NUM.findall(text)]
    ranges = [(int(a), int(b)) for a, b in RE_CIT_NUM_RANGE.findall(text)]
    author_year = RE_CIT_AUTHOR_YEAR.findall(text)

    num_set = set(nums)
    for a, b in ranges:
        if a <= b and (b - a) <= 2000:
            num_set.update(range(a, b + 1))

    uses_numeric = len(num_set) > 0
    uses_author_year = len(author_year) > 0

    ref_section = ""
    m = re.search(r"(?im)^\s*(literatur|literaturverzeichnis|references|bibliography)\s*$", text)
    if m:
        ref_section = text[m.start():]

    ref_nums = set()
    if ref_section:
        for line in ref_section.splitlines():
            m1 = re.match(r"^\s*\[(\d{1,4})\]\s+", line)
            m2 = re.match(r"^\s*(\d{1,4})\.\s+", line)
            if m1:
                ref_nums.add(int(m1.group(1)))
            elif m2:
                ref_nums.add(int(m2.group(1)))

    missing_in_refs = sorted(list(num_set - ref_nums)) if (uses_numeric and ref_nums) else []
    unused_in_text = sorted(list(ref_nums - num_set)) if (uses_numeric and ref_nums) else []

    doi_count = len(RE_DOI.findall(text))
    url_count = len(RE_URL.findall(text))

    flags = []
    if uses_numeric and uses_author_year:
        flags.append("Gemischte Zitierstile erkannt (numerisch und Autor-Jahr).")
    if uses_numeric and ref_section and ref_nums and missing_in_refs:
        flags.append("Einige numerische Zitate erscheinen nicht im Referenzabschnitt (mögliche Inkonsistenz).")
    if uses_numeric and ref_section and ref_nums and unused_in_text:
        flags.append("Einige Referenzeinträge scheinen im Text nicht zitiert (prüfen, ob korrekt).")
    if not ref_section:
        flags.append("Kein eindeutiger Referenzabschnitt gefunden (Heuristik).")

    return {
        "uses_numeric": uses_numeric,
        "uses_author_year": uses_author_year,
        "numeric_citations_in_text_count": len(num_set),
        "author_year_citations_in_text_count": len(author_year),
        "reference_entries_numeric_count": len(ref_nums),
        "missing_numeric_citations_in_refs": missing_in_refs[:50],
        "unused_reference_entries_not_cited": unused_in_text[:50],
        "doi_count": doi_count,
        "url_count": url_count,
        "flags": flags
    }


def anomaly_risk_score(text: str,
                       zw: Dict[str, int],
                       odd: Dict[str, int],
                       bidi: Dict[str, int],
                       ctrl: Dict[str, int],
                       metrics: Dict[str, float]) -> Tuple[float, Dict[str, float]]:
    chars = metrics.get("chars", 0.0) or float(len(text))
    anom_count = sum(zw.values()) + sum(odd.values()) + sum(bidi.values())
    ctrl_count = sum(ctrl.values())

    anom_rate = (anom_count / chars * 10000.0) if chars else 0.0
    ctrl_rate = (ctrl_count / chars * 10000.0) if chars else 0.0

    tri_ratio = metrics.get("top_trigram_ratio", 0.0)
    comp_ratio = metrics.get("compression_ratio", 0.0)
    std_sent = metrics.get("std_sentence_len_words", 0.0)
    avg_sent = metrics.get("avg_sentence_len_words", 0.0)

    unicode_component = min(100.0, anom_rate * 8.0)
    control_component = min(100.0, ctrl_rate * 12.0)
    repetition_component = min(100.0, tri_ratio * 350.0)

    uniformity_component = 0.0
    if avg_sent > 0:
        ratio = std_sent / avg_sent
        uniformity_component = max(0.0, (0.30 - ratio) * 260.0)

    compression_component = max(0.0, (0.34 - comp_ratio) * 260.0) if comp_ratio > 0 else 0.0

    score = (
        0.35 * unicode_component +
        0.20 * control_component +
        0.20 * repetition_component +
        0.15 * uniformity_component +
        0.10 * compression_component
    )
    score = max(0.0, min(100.0, score))

    components = {
        "unicode_component": unicode_component,
        "control_component": control_component,
        "repetition_component": repetition_component,
        "uniformity_component": uniformity_component,
        "compression_component": compression_component,
        "total": score
    }
    return score, components


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="PDF Artefakt-Analyse", layout="wide")
st.title("PDF Upload: Artefakt-, Struktur- und Konsistenzanalyse (Prototyp)")

st.write(
    "Analysefokus: technische/strukturelle Auffälligkeiten in PDFs (Artefakte, Extraktionsprobleme, Zitations- und Konsistenzindikatoren). "
    "Ausgabe: konkrete Befunde plus neutraler Anomalie-Score. Nicht geeignet als 'KI-Nachweis'."
)

st.info(
    "Privacy-Hinweis: Upload wird nur im Arbeitsspeicher verarbeitet. Bitte keine vertraulichen personenbezogenen Daten hochladen."
)

uploaded = st.file_uploader("PDF hochladen", type=["pdf"])
if uploaded is None:
    st.info("Bitte eine PDF hochladen.")
    st.stop()

pdf_bytes = uploaded.getvalue()

left, right = st.columns([1.2, 1.0], gap="large")

with left:
    st.subheader("Preview")
    b64 = base64.b64encode(pdf_bytes).decode("utf-8")
    html = (
        '<iframe src="data:application/pdf;base64,'
        + b64
        + '" width="100%" height="780px" style="border: 1px solid #ddd; border-radius: 6px;"></iframe>'
    )
    st.markdown(html, unsafe_allow_html=True)

with right:
    st.subheader("Extraktion")
    extraction = extract_pdf_text(pdf_bytes)

    st.write(f"Seiten (pypdf): {extraction.pages}")
    st.write(f"Methode: {extraction.extraction_method}")
    st.write(f"Hinweis: {extraction.extraction_note}")

    if extraction.metadata:
        with st.expander("PDF-Metadaten", expanded=False):
            for k, v in extraction.metadata.items():
                st.write(f"{k}: {v}")

    text = extraction.text
    page_texts = extraction.page_texts

    if not text or len(text) < 200:
        st.warning("Sehr wenig Text extrahiert. Bei Scan-PDFs ist Analyse stark eingeschränkt.")

    zw = count_named_chars(text, ZERO_WIDTH) if text else {}
    odd = count_named_chars(text, ODD_SPACES) if text else {}
    bidi = count_named_chars(text, BIDI_CONTROLS) if text else {}
    ctrl = find_control_chars(text) if text else {}

    metrics = basic_text_metrics(text) if text else {}
    readability = german_readability_approx(text) if text else {}

    score, components = anomaly_risk_score(text, zw, odd, bidi, ctrl, metrics if metrics else {})

    st.markdown("---")
    st.subheader("Anomalie-Score (technisch, neutral)")
    st.write("Interpretation: höher = mehr technische/strukturelle Auffälligkeiten (z. B. ungewöhnliche Unicode-Zeichen, Steuerzeichen, stark uniforme Muster).")
    st.write(f"Score: {score:.1f} / 100")
    st.progress(int(round(score)))

    with st.expander("Score-Komponenten", expanded=False):
        for k, v in components.items():
            st.write(f"{k}: {v:.1f}")

    st.markdown("---")
    st.subheader("Artefakte (global)")
    c1, c2 = st.columns(2)

    with c1:
        st.write("Zero-Width / Word-Joiner")
        if zw:
            st.json(zw)
            ctx = sample_contexts(text, list(ZERO_WIDTH.keys()), window=35, max_hits=8)
            if ctx:
                st.write("Kontextbeispiele (⟦ ⟧ markiert):")
                for s in ctx:
                    st.code(s)
        else:
            st.write("Keine gefunden.")

        st.write("Bidi-Steuerzeichen")
        if bidi:
            st.json(bidi)
            ctx = sample_contexts(text, list(BIDI_CONTROLS.keys()), window=35, max_hits=8)
            if ctx:
                st.write("Kontextbeispiele (⟦ ⟧ markiert):")
                for s in ctx:
                    st.code(s)
        else:
            st.write("Keine gefunden.")

    with c2:
        st.write("Ungewöhnliche Whitespace-Zeichen (NBSP/Thin Space/…)")
        if odd:
            st.json(odd)
            ctx = sample_contexts(text, list(ODD_SPACES.keys()), window=35, max_hits=8)
            if ctx:
                st.write("Kontextbeispiele (⟦ ⟧ markiert):")
                for s in ctx:
                    st.code(s)
        else:
            st.write("Keine gefunden.")

        st.write("ASCII-Steuerzeichen")
        if ctrl:
            st.json(ctrl)
        else:
            st.write("Keine gefunden (oder nur normale Newlines/Tabs in geringer Zahl).")

    st.markdown("---")
    st.subheader("Seitenbasierte Analyse (Heatmap)")

    page_analyses = analyze_pages(page_texts) if page_texts else []
    if page_analyses:
        data = []
        for pa in page_analyses:
            data.append([
                pa.anomalies_zero_width,
                pa.anomalies_odd_spaces,
                pa.anomalies_bidi,
                pa.anomalies_controls,
            ])

        fig = plt.figure()
        ax = fig.add_subplot(111)
        im = ax.imshow(data, aspect="auto")
        ax.set_yticks(range(len(page_analyses)))
        ax.set_yticklabels([str(pa.page_index) for pa in page_analyses])
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xticklabels(["ZeroWidth", "OddSpaces", "Bidi", "Controls"])
        ax.set_xlabel("Anomalie-Kategorie")
        ax.set_ylabel("Seite")
        ax.set_title("Anomalien pro Seite (Heatmap)")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        st.pyplot(fig, clear_figure=True)

        with st.expander("Tabellarische Seitenwerte", expanded=False):
            for pa in page_analyses[:300]:
                st.write(
                    f"Seite {pa.page_index}: chars={pa.chars}, words={pa.words}, "
                    f"zw={pa.anomalies_zero_width}, odd={pa.anomalies_odd_spaces}, "
                    f"bidi={pa.anomalies_bidi}, ctrl={pa.anomalies_controls}, "
                    f"doi={pa.doi_count}, url={pa.url_count}"
                )
    else:
        st.write("Keine Seitenanalyse möglich (keine Seiten-Texte extrahiert).")

    st.markdown("---")
    st.subheader("Zitations- und Referenzchecks (heuristisch)")
    if text:
        cit = citation_checks(text)
        st.json(cit)
        if cit.get("flags"):
            st.write("Hinweise:")
            for f in cit["flags"]:
                st.write(f"- {f}")

    st.markdown("---")
    st.subheader("Stil-/Strukturmetriken (neutral)")
    if metrics:
        st.write(f"Zeichen: {int(metrics['chars'])} | Wörter: {int(metrics['words'])} | Sätze: {int(metrics['sentences'])}")
        st.write(
            f"Ø Satzlänge (Wörter): {metrics['avg_sentence_len_words']:.1f} | "
            f"StdAbw Satzlänge: {metrics['std_sentence_len_words']:.1f} | "
            f"TTR: {metrics['type_token_ratio']:.3f}"
        )
        st.write(
            f"Top-Trigram-Ratio: {metrics['top_trigram_ratio']:.4f} | "
            f"Kompressionsratio (zlib): {metrics['compression_ratio']:.3f}"
        )
        st.write(
            f"Wörter/Satz (approx.): {readability['words_per_sentence']:.1f} | "
            f"Zeichen/Wort (approx.): {readability['chars_per_word']:.2f}"
        )
    else:
        st.write("Nicht genügend Text für Kennzahlen.")

    with st.expander("Extrahierter Text (Auszug)", expanded=False):
        st.text_area("Text (erste 20.000 Zeichen)", value=(text[:20000] if text else ""), height=280)
