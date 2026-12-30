"""Pillar 2: Deterministic 2020–2023 Oral/Spotlight writing statistics & anti-AI-prose extractor.

Computes structured, PDF-apples-to-apples text, structure, concept-load, defensive-hedging,
prose-table duplication, citation-lineage, and macro-budget metrics across seven families:
  A. Number overload & burstiness (excluding citation years & structural refs)
  B. Concept load, coined/one-off terms, code primitives, synonym cycling & parentheticals
  C. Main-body defensive hedging & preemptive reviewer-appeasement prose
  D. Figure/table overload, prose-to-table number duplication & table column heterogeneity
  E. Citation health, reference age/lineage, preprint/web share, laundry-lists & narrative ratio
  F. Rhythm, syntax, voice, local paragraph coherence, vivid verbs & empirical lexical rarity
  G. Macro section & visual page budget (explicitly NOT penalizing large appendices)

Note on discourse flow:
  Natural discourse transitions (e.g., "Importantly,", "Notably,", "Moreover,") and
  rhetorical guiding questions ("This raises a key question: ...") improve narrative flow
  and are intentionally NOT penalized.
"""
from __future__ import annotations

import collections
import math
import re
import zlib
from typing import Any

import numpy as np

from ..layout import ZONES, prefix, spot_blocks, spot_prose
from ..pdf_parser import Paragraph, ParsedPaper, find_truncated_dot_abbrs
from .word_lm import compute_echo_delta_pct, tokenize_lm_sentence

# Standard ubiquitous abbreviations that do not require first-use expansion
STANDARD_ACRONYMS = {
    "AI", "ML", "DL", "RL", "NLP", "CV", "LLM", "LLMS", "VLM", "VLMS", "LM", "LMS",
    "CPU", "CPUS", "GPU", "GPUS", "TPU", "RAM", "ROM", "SSD", "HDD", "IO", "OS",
    "API", "APIS", "URL", "URLS", "HTTP", "HTTPS", "TCP", "UDP", "IP", "DNS", "SSH", "CLI", "GUI", "UI", "UX",
    "PDF", "HTML", "CSS", "JSON", "YAML", "XML", "CSV", "SQL", "PNG", "JPG", "JPEG", "SVG", "RGB", "HSV",
    "GB", "MB", "KB", "TB", "MS", "NS", "US", "HZ", "GHZ", "MHZ", "USD", "EUR", "RMB", "CNY",
    "ID", "IDS", "OK", "VS", "ET", "AL", "IE", "EG", "CF", "ETC", "FIG", "TAB", "SEC", "APP", "EQ",
    "ACL", "EMNLP", "NAACL", "ICLR", "ICML", "NEURIPS", "NIPS", "CVPR", "ICCV", "ECCV", "AAAI", "OSDI", "NSDI", "SOSP", "SIGCOMM",
    "MIT", "BSD", "GPL", "CC", "USA", "UK", "EU", "UTC", "ISO", "IEEE", "ACM",
    "RNN", "CNN", "MLP", "GAN", "VAE", "PCA", "SVD", "SGD", "KL", "MSE", "MAE", "RMSE", "AUC", "ROC", "F1", "EM", "BLEU", "ROUGE",
    "CI", "CIS", "SD", "SE", "IQR", "STD", "AVG", "MIN", "MAX", "CDF", "IID", "OOD", "SOTA",
    "Q1", "Q2", "Q3", "Q4", "P50", "P90", "P95", "P99", "L1", "L2", "2D", "3D",
    "GPT", "BERT", "LSTM", "GRU", "VIT", "CLIP", "RESNET", "LORA", "PPO", "DPO", "SFT", "RAG", "BM25",
    "II", "III", "IV", "VI", "VII", "VIII", "IX", "XI", "XII",
}

# Deterministic statistical/defensive audit notation (belongs in Appendix; advisory hotspot only, NOT style gate)
DEFENSIVE_HEDGE_PATTERNS = [
    r"\b(?:robustness\s+check|sanity\s+check|sensitivity\s+(?:check|analysis)|stress\s+test)\b",
    r"\b(?:mcnemar|bootstrap\s+(?:ci|confidence|resampl)|wilcoxon|mann[\-\s]?whitney|paired\s+permutation|bonferroni|cohen'?s?\s+(?:d|kappa)|fleiss'?s?\s+kappa|krippendorff|inter[\-\s]?annotator|judge\s+agreement)\b",
    r"\b(?:zero[\-\s]?imput|ungraded\s+(?:runs?|cells?|tasks?)|attrition\s+(?:rate|audit|analysis))\b",
]
DEFENSIVE_HEDGE_RE = re.compile("|".join(DEFENSIVE_HEDGE_PATTERNS), re.I)

# Rule-of-three / triadic parallel coordination (linear, non-backtracking)
TRIADIC_LIST_RE = re.compile(
    r"\b[a-z][a-z\-]{2,20}(?:\s+[a-z][a-z\-]{2,20}){0,2},\s+[a-z][a-z\-]{2,20}(?:\s+[a-z][a-z\-]{2,20}){0,2},\s+and\s+[a-z][a-z\-]{2,20}\b"
)

FIRST_PERSON_WE_RE = re.compile(r"\b(?:we|our|ours|us)\b", re.I)

# Natural language breathing room (pure alphabetic function words & auxiliary/modal verbs)
FUNC_WORDS = {
    "the", "a", "an", "of", "to", "in", "for", "on", "with", "at", "by", "from", "as", "into", "through",
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "can", "could", "may", "might", "will", "would", "shall", "should", "must",
    "that", "which", "who", "whom", "whose", "this", "these", "those", "it", "its", "they", "them", "their", "we", "our", "us",
    "and", "or", "but", "if", "then", "than", "so", "because", "while", "although", "though", "when", "where", "whether",
    "not", "no", "nor", "only", "also", "more", "most", "very", "such", "each", "both", "all", "some", "any", "one", "other",
}
AUX_BE_MODAL = {
    "is", "are", "was", "were", "be", "been", "being",
    "can", "could", "may", "might", "will", "would", "shall", "should", "must",
    "have", "has", "had", "do", "does", "did",
}
# Inline scoreboard telemetry shorthand ("24.4% vs. 15.4%", "+9.0 pp", "31/100", "28.1% -> 3.4%")
SCOREBOARD_RE = re.compile(
    r"(?:\bvs\.?\b|\bpp\b|\b\d{1,3}/\d{2,3}\b|[+−\-]\d+(?:\.\d+)?\s*(?:%|pp\b)|→|\d+(?:\.\d+)?\s*[–\-]\s*\d+(?:\.\d+)?%)",
    re.I,
)
# Explicit causal & reasoning connectives (human argumentation chain vs flat enumeration)
CAUSAL_RE = re.compile(
    r"\b(?:because|since|therefore|thus|hence|consequently|implies|leads?\s+to|results?\s+in|due\s+to|assume|assuming|suppose|if\s+[^,]{3,40},\s+then|why\s+)\b",
    re.I,
)
# Plain human meta-discourse reader orientation signposts
SIGNPOST_RE = re.compile(
    r"\b(?:in\s+this\s+section|next,\s+we|we\s+now\s+|as\s+shown\s+in\s+(?:fig|tab)|(?:figure|fig\.|table|tab\.)\s*\d+\s+(?:shows|presents|illustrates|summarizes|compares|plots))\b",
    re.I,
)

# Sentence-tail tack-ons
TAIL_PAREN_RE = re.compile(r"\([^()]{8,240}\)\s*[.!?]\s*$")
TAIL_CAVEAT_RE = re.compile(
    r",\s+(?:while|whereas|although|though|despite|albeit|even\s+though|except\s+(?:for|that|when)|with\s+(?:only|the\s+exception))\b[^.!?]{8,220}[.!?]\s*$",
    re.I,
)
TAIL_PARTICIPLE_RE = re.compile(
    r",\s+(?:highlighting|demonstrating|underscoring|revealing|confirming|illustrating|ensuring|enabling|yielding|showing|making|leaving|indicating|suggesting|reflecting|providing|offering|achieving|delivering|preserving|avoiding|reducing|increasing|improving|capturing|pulling|lifting|cutting|widening|putting|keeping|holding|marking|limiting)\b[^.!?]{6,220}[.!?]\s*$",
    re.I,
)
_PURE_REF_PAREN_RE = re.compile(
    r"\(\s*(?:see\s+)?(?:Figures?|Figs?\.|Tables?|Tabs?\.|Sections?|Secs?\.|Appendices|Appendix|Equations?|Eqs?\.|Listings?|§)\s*[A-Za-z0-9.\-–,\s&and]+\)\s*[.!?]\s*$",
    re.I,
)

# Linear O(n) pre-nominal modifier stack detector
_MODIFIER_SINGLE = {
    "non", "multi", "single", "cross", "self", "open", "high", "low", "full", "raw",
    "pure", "clean", "strict", "fixed", "blind", "real", "core", "main", "new", "prior",
    "flat", "short", "long", "large", "small", "early", "late", "final", "exact", "direct",
    "local", "shared", "static", "dynamic", "manual", "simple", "minimal", "typical",
    "general", "central", "initial", "primary", "overall", "average", "matched", "unified",
    "passing", "failing", "unseen", "held", "hidden", "sparse", "dense", "narrow", "broad",
    "complete", "continuous", "automated", "isolated", "external", "internal", "parallel",
    "concurrent", "persistent", "stateless", "stateful", "independent", "controlled",
    "unconditional", "conditional", "downstream", "upstream", "offline", "online",
}
_MODIFIER_STOP = {
    "the", "and", "for", "with", "from", "into", "over", "under", "more", "most", "very",
    "also", "only", "both", "each", "some", "such", "many", "much", "than", "then", "when",
    "where", "which", "while", "after", "before", "between", "through", "during", "without",
    "within", "across", "among", "against", "about", "above", "below", "this", "that",
    "these", "those", "have", "been", "were", "being", "their", "there", "using", "based",
    "show", "shows", "yield", "yields", "make", "makes", "give", "gives", "take", "takes",
}
_MOD_SUFFIX_RE = re.compile(r"^[a-z]{4,}(?:ed|ing|al|ic|ive|ary|ory|ble|ous|ful|less|ent|ant)$")


def find_modifier_stacks(text: str) -> list[str]:
    """O(n) linear scan for >=3 consecutive pre-nominal modifiers + head noun."""
    stacks: list[str] = []
    for seg in re.split(r"[,.;:!?()\[\]]+", text):
        toks = re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", seg)
        n = len(toks)
        i = 0
        while i < n - 3:
            run = []
            j = i
            while j < n:
                t = toks[j]
                tl = t.lower()
                if tl in _MODIFIER_STOP or not any(c.isalpha() for c in tl):
                    break
                is_mod = ("-" in tl and len(tl) >= 4) or (tl in _MODIFIER_SINGLE) or bool(_MOD_SUFFIX_RE.match(tl))
                if is_mod:
                    run.append(t)
                    j += 1
                else:
                    break
            if len(run) >= 3 and j < n:
                head = toks[j]
                hl = head.lower()
                if hl not in _MODIFIER_STOP and head.isalpha() and len(head) >= 3:
                    stacks.append(" ".join(run + [head]))
                    i = j + 1
                    continue
            i = max(i + 1, j)
    return stacks


# Orthogonal evaluation dimensions for Semantic Entropy (paragraphs, captions & tables)
METRIC_DIM_PATTERNS = {
    "accuracy_score": re.compile(r"\b(?:accurac(?:y|ies)|pass\s*rate|scores?|f1|bleu|rouge|auc|precision|recall|loss|perplexity|reward|win\s*rate|error\s*rate)\b", re.I),
    "speed_latency": re.compile(r"\b(?:latency|wall[\-\s]?time|speedup|throughput|makespan|timeout|timed?\s*out|\d+\s*(?:ms|sec|min|hr)\b|p95|p99|fast(?:er)?|slow(?:er)?)\b", re.I),
    "cost_tokens": re.compile(r"\b(?:tokens?|cost|spend|dollar|\$\d|budget|uncached|cached|cache\s*hit|amortiz\w*|flops?|gigabytes?|megabytes?|\d+\s*(?:gb|mb|kb)\b)\b", re.I),
    "stat_tests": re.compile(r"(?:\bp\s*[=<>≤≥]\s*0?\.\d|\b\d{2}%\s*ci\b|\bconfidence\s+interval|\bmcnemar\b|\bkendall\b|\bspearman\b|\bpearson\b|\bbootstrap\b|\bpaired\s+t[\-\s]?test\b|±|\bkappa\b|\bκ\s*=|\bρ\s*=|\bτ\s*=)", re.I),
    "errors_attrition": re.compile(r"\b(?:attrition|crashed?|failures?|failed|errors?|empty[_\s]response|omitted|outliers?|malformed|conflicts?|collisions?|exploits?)\b", re.I),
    "scale_counts": re.compile(r"\b(?:\d{2,}\s*(?:runs?|tasks?|repos?|repositories|models?|agents?|queries|questions|seeds?|cells?|pairs?|domains?|files?|samples?|examples?))\b", re.I),
}

# Closed-class discourse & fraction patterns (all 4-paper + 119-ref validated, zero open-class blacklists)
WITHOUT_CLAUSE_RE = re.compile(r"\bwithout\s+[a-zA-Z]", re.I)
BECAUSE_OPENER_RE = re.compile(r"^\s*Because\b")
LATIN_ABBR_RE = re.compile(r"(?:\b(?:e\.g\.|i\.e\.|etc\.|cf\.)|\bvs\.)", re.I)
SPELLED_FRAC_RE = re.compile(
    r"\b(?:(?:two|three|four|five|six|seven|eight|nine)\s+(?:thirds|fourths|quarters|fifths|sixths|eighths|tenths)"
    r"|(?:a|one)\s+(?:half|third|quarter|fifth|sixth|eighth|tenth)(?=\s+of\b|[.,;:!?)\]]|$)"
    r"|(?:one|two|three|four)\s+in\s+(?:three|four|five|six|seven|eight|nine|ten|twelve|twenty)\b"
    r"|(?:nearly|almost|roughly|about|over)\s+(?:half|a\s+third|a\s+quarter|two\s+thirds|three\s+quarters|four\s+fifths))\b",
    re.I,
)

_CORE_MOD_NON_MOD = {
    "the","a","an","of","in","to","for","on","with","at","by","from","as","is","are","was","were","be","been","being",
    "that","this","these","those","our","their","its","my","your","his","her","each","every","any","some","all","both",
    "more","most","less","least","many","much","few","several","other","another","same","such","only","also","very","just",
    "one","two","three","four","five","six","seven","eight","nine","ten","first","second","third","last","next","own",
    "not","no","nor","or","and","but","if","when","where","which","who","whom","whose","what","how","why","than","then",
    "into","onto","over","under","above","below","between","among","across","within","without","through","throughout",
    "about","after","before","during","since","until","while","whereas","although","though","because","so","yet","still",
    "can","could","may","might","will","would","shall","should","must","have","has","had","do","does","did","we","it",
    "they","them","us","he","she","you","i","there","here","per","via","vs","et","al","eg","ie","however","therefore",
    "thus","hence","moreover","furthermore","instead","otherwise","finally","overall","specifically",
    "figure","fig","table","tab","section","sec","appendix","app","equation","eq","algorithm","alg","theorem","lemma",
    "shows","show","showed","shown","demonstrates","demonstrate","indicates","indicate","suggests","suggest","reveals","reveal",
    "achieves","achieve","achieved","improves","improve","reduces","reduce","increases","increase","remains","remain",
    "becomes","become","produces","produce","creates","create","returns","return","receives","receive","contains","contain",
    "holds","hold","runs","run","running","performs","perform","computes","compute","measures","measure","evaluates","evaluate",
    "compares","compare","tests","test","checks","check","matches","match","reaches","reach","drops","drop","falls","fall",
    "rises","rise","grows","grow","keeps","keep","leaves","leave","puts","put","brings","bring","leads","lead","causes","cause",
    "helps","help","prevents","prevent","avoids","avoid","fixes","fix","writes","write","reads","read","sends","send",
    "connects","connect","links","supports","support","enables","enable","disables","disable","spawns","spawn","resets","reset",
    "routes","route","splits","split","merges","merge","tracks","track","scores","rates","penalizes","verifies","verify",
    "uses","use","used","using","makes","make","made","gives","give","given","takes","take","taken","finds","find","found",
    "gets","get","sets","set","lets","let","allows","allow","provides","provide","includes","include","requires","require",
    "needs","need","builds","build","built","adds","add","calls","call","works","work","fails","fail","passes","pass",
    "introduce","introduced","introducing","present","presented","presenting","describe","described","describing",
    "propose","proposed","proposing","evaluate","evaluated","evaluating","compare","compared","comparing",
    "enters","enter","entering","exits","exit","getting","combining","combine","ship","ships","shipped",
    "settle","settled","settling","train","trained","training","test","tested","testing","run","ran","running",
    "study","studied","studying","consider","considered","considering","define","defined","defining","design","designed",
    "report","reported","reporting","measure","measured","measuring","analyze","analyzed","analyzing","inspect","inspected",
}


def _singular_noun(w: str) -> str:
    if w.endswith("ies") and len(w) > 5:
        return w[:-3] + "y"
    if w.endswith("es") and len(w) > 5 and w[-3] in "sxzh":
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss") and not w.endswith("us") and not w.endswith("is") and len(w) > 4:
        return w[:-1]
    return w

# Main-body statistical quantile / CI / p-value clutter (belongs in Appendix per empirical pre-2022 P50=0.00)
STAT_CLUTTER_RE = re.compile(
    r"(?:\b\d{2}%\s*CIs?\b|\bconfidence\s+intervals?\b|\bP(?:10|25|50|75|90|95|99)\b|\bIQR\b|\bp\s*[<=>≤≥]\s*0?\.\d+|\bκ\s*=|\bρ\s*=|\bbootstrap\b|±\s*\d+(?:\.\d+)?%?)",
    re.I,
)

# Spelled-out multi-digit/decimal percentages or metrics (anti-hack against writing "twenty-four percent")
SPELLED_NUM_RE = re.compile(
    r"\b(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[\-\s](?:one|two|three|four|five|six|seven|eight|nine))?\s*(?:percent|per\s+cent|points?|times|fold|runs?|tasks?|models?|hours?|minutes?|seconds?|million|thousand|hundred)\b"
    r"|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen)\s+point\s+(?:zero|one|two|three|four|five|six|seven|eight|nine)\b",
    re.I,
)

# Codex R1 Feature-Mining discoveries (all pure-Python, LOO-verified on 118 pre-2022 papers, max|rho|<=0.59)
COMMA_PIVOT_RE = re.compile(r",\s+(?:while|whereas|yet)\b", re.I)
SPATIAL_PREPS = {
    "across", "over", "under", "within", "beyond", "through", "against", "along",
    "throughout", "into", "past", "inside", "outside", "around",
}
ALL_PREPS = SPATIAL_PREPS | {
    "of", "in", "to", "for", "with", "on", "by", "from", "at", "as",
    "between", "among", "during", "before", "after", "about", "without",
}
PRONOUN_OPENER_RE = re.compile(
    r"^(?:(?:It|This|These|They|That|Those|Such|There)\b"
    r"|(?:However|Therefore|Thus|Hence|Moreover|Furthermore|Specifically|Indeed|Instead|Notably|Importantly),?\s+(?:it|this|these|they|that|those|such|there)\b)"
)
GERUND_OPENER_RE = re.compile(
    r"^(?!During\b|Using\b|Following\b|Assuming\b|Including\b|Regarding\b|Considering\b|Starting\b|Building\s+on\b)[A-Z][a-z]{3,}ing\s+[a-z]"
)
PASSIVE_BE_RE = re.compile(
    r"\b(?:is|are|was|were|be|been)\s+(?:not\s+)?(?:[a-z]{3,}ly\s+)?[a-z]{3,}(?:ed|en|wn|ht|lt|pt)\b",
    re.I,
)
COPULA_PRED_RE = re.compile(
    r"\b(?:is|are|was|were)\s+(?:not\s+)?(?:a|an|the|more|less|very|highly|often|always|never|still|also|only|simply|directly|closely|strongly|significantly|substantially|nearly|roughly|approximately|equal|similar|different|higher|lower|better|worse|larger|smaller|faster|slower|consistent|comparable|important|critical|essential|sufficient|necessary|possible|impossible|clear|unclear|difficult|easy|hard|prone|sensitive|robust|independent|proportional|equivalent)\b",
    re.I,
)
INFINITIVE_TO_RE = re.compile(
    r"\bto\s+(?!the\b|a\b|an\b|our\b|their\b|this\b|that\b|these\b|those\b|each\b|all\b|both\b|its\b|his\b|her\b|my\b|your\b|be\b|which\b|whom\b|one\b|two\b|three\b|four\b|five\b|more\b|most\b|some\b|any\b|other\b|such\b|what\b|how\b|where\b|when\b)[a-z]{3,16}\b"
)
END_APPENDIX_RE = re.compile(
    r"\([^()]{0,40}\b(?:appendix|appendices|supplementary|supplement)\b[^()]{0,25}\)\s*[.!?]\s*$",
    re.I,
)
_DET_OR_FUNC_OPENERS = {
    "the", "a", "an", "this", "that", "these", "those", "we", "our", "it", "they", "there", "such",
    "in", "on", "for", "to", "by", "with", "at", "as", "from", "when", "while", "if", "although", "though",
    "because", "since", "however", "moreover", "furthermore", "importantly", "notably", "specifically",
    "finally", "next", "first", "second", "third", "here", "then", "thus", "therefore", "hence", "instead",
    "unlike", "given", "after", "before", "during", "between", "among", "figure", "fig", "table", "tab",
    "section", "sec", "appendix", "equation", "eq", "algorithm", "theorem", "lemma", "proposition",
    "each", "every", "all", "both", "some", "many", "most", "one", "two", "three", "four", "five",
    "no", "not", "only", "also", "another", "other", "similarly", "consequently", "additionally",
    "meanwhile", "nevertheless", "nonetheless", "conversely", "overall",
}

_BIGRAM_STOP = {
    "the", "a", "an", "of", "to", "in", "for", "on", "with", "at", "by", "from", "as", "into", "through",
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "can", "could", "may", "might", "will", "would", "shall", "should", "must", "that", "which", "who",
    "this", "these", "those", "it", "its", "they", "them", "their", "we", "our", "us", "and", "or", "but",
    "if", "then", "than", "so", "because", "while", "although", "when", "where", "not", "no", "nor", "only",
    "also", "more", "most", "very", "such", "each", "both", "all", "some", "any", "one", "two", "three",
    "four", "five", "six", "seven", "eight", "nine", "ten", "other", "first", "second", "third", "many",
    "much", "few", "several", "same", "different", "new", "using", "used", "use", "based", "given", "shown",
    "shows", "show", "figure", "table", "section", "appendix", "et", "al", "however", "therefore", "thus",
    "between", "among", "across", "under", "over", "above", "below", "during", "within", "without", "after",
    "before", "against", "about", "per", "via",
}


def metric_dimension_profile(text: str) -> tuple[int, float]:
    """Return (n_distinct_dims, shannon_entropy_bits) across 6 orthogonal evaluation dimensions."""
    counts = []
    for pat in METRIC_DIM_PATTERNS.values():
        c = len(pat.findall(text))
        if c > 0:
            counts.append(c)
    if not counts:
        return 0, 0.0
    tot = sum(counts)
    ent = -sum((c / tot) * math.log2(c / tot) for c in counts)
    return len(counts), round(ent, 3)


PARTICIPLE_TAIL_RE = re.compile(
    r",\s+(?:highlighting|demonstrating|underscoring|revealing|confirming|illustrating|ensuring|enabling|yielding|showing|making|leaving|indicating|suggesting|reflecting|providing|offering|achieving|delivering|preserving|avoiding|reducing|increasing|improving|capturing)\b",
    re.I,
)

CONTRASTIVE_FRAME_RE = re.compile(
    r"\b(?:not\s+(?:just|only|merely|simply)\b.{1,60}?\bbut(?:\s+also)?\b|rather\s+than\b|instead\s+of\b|does\s+not\s+(?:merely|simply|just)\b|goes?\s+beyond\b|in\s+contrast\s+to\b|as\s+opposed\s+to\b)",
    re.I,
)

CODE_IDENT_RE = re.compile(
    r"(?:"
    r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b"
    r"|\b[a-z]{2,}[A-Z][a-zA-Z0-9]*\b"
    r"|(?:^|\s)--[a-z][a-z0-9\-]+"
    r"|\b[A-Za-z0-9_\-]+\.(?:py|sh|json|jsonl|csv|md|yml|yaml|txt|sql|rs|go|ts|js|cpp|cc|h|toml|cfg|conf|log)\b"
    r"|(?<!https:)(?<!http:)/[a-z][a-z0-9_\-]+(?:/[a-zA-Z0-9_\-.]+)+"
    r"|\b[a-z][a-z0-9_]*\(\)"
    r"|\b[a-z]{2,}_[a-z0-9_]+=[a-z0-9_.]+\b"
    r"|\brc=\d+\b"
    r")"
)
CODE_IDENT_IGNORE = {
    "LaTeX", "BibTeX", "PyTorch", "TensorFlow", "GitHub", "GitLab", "OpenAI", "DeepSeek",
    "YouTube", "JavaScript", "TypeScript", "MacBook", "iPhone", "iPad", "arXiv", "openReview",
    "eBay", "gRPC", "macOS", "iOS", "kNN", "pValue", "tSNE",
}

STRUCT_REF_RE = re.compile(
    r"\b(?:Figures?|Figs?\.|Tables?|Tabs?\.|Sections?|Secs?\.|Appendices|Appendix|Equations?|Eqs?\.|Algorithms?|Algs?\.|Listings?|Chapters?|Tasks?|Steps?|Pages?|Parts?|Lines?|Stages?|Phases?|Rounds?|Seeds?|Tiers?|Levels?|Groups?|Arms?|Quartiles?|Layers?|Blocks?|Heads?)\s*[A-Z]?\d+(?:\.\d+)*(?:\s*[–\-—]\s*[A-Z]?\d+(?:\.\d+)*)?(?:\s*\([a-z](?:[–\-][a-z])?\))?"
    r"|§\s*\d+(?:\.\d+)*"
    r"|\b[A-Z]\.\d+\b",
    re.I,
)

PAREN_CITE_RE = re.compile(
    r"\((?:[^()]{0,160}?(?:[A-Z][A-Za-z'\-]{1,22}(?:\s+et\s+al\.|\s+(?:and|&)\s+[A-Z][A-Za-z'\-]{1,22})?,?\s*(?:19[6-9]\d|20[0-2]\d)[a-z]?)(?:\s*;\s*[^()]{0,120}?(?:19[6-9]\d|20[0-2]\d)[a-z]?)*)\)"
    r"|\(\s*(?:19[6-9]\d|20[0-2]\d)[a-z]?(?:\s*[,;]\s*(?:19[6-9]\d|20[0-2]\d)[a-z]?)*\s*\)"
    r"|\[(?:[^\[\]]{0,160}?(?:[A-Z][A-Za-z'\-]{1,22}(?:\s+et\s+al\.|\s+(?:and|&)\s+[A-Z][A-Za-z'\-]{1,22})?,?\s*(?:19[6-9]\d|20[0-2]\d)[a-z]?)(?:\s*;\s*[^\[\]]{0,120}?(?:19[6-9]\d|20[0-2]\d)[a-z]?)*)\]"
    r"|\[\s*(?:19[6-9]\d|20[0-2]\d)[a-z]?(?:\s*[,;]\s*(?:19[6-9]\d|20[0-2]\d)[a-z]?)*\s*\]"
)
NUM_CITE_RE = re.compile(r"(?<!\w)\[\s*\d{1,3}(?:\s*[,;–\-]\s*\d{1,3})*\s*\]")
ROUND_NUM_CITE_RE = re.compile(r"(?<!\w)\(\s*\d{1,3}(?:\s*[,;–\-]\s*\d{1,3})*\s*\)")
_NOT_NUM_CITE_BEFORE_RE = re.compile(
    r"\b(?:scores?|values?|range(?:\s+of)?|scale(?:\s+of)?|ci|interval(?:\s+of)?|weights?|vector|array|list|set|indices|dims?|shape|bounds?|percentiles?|quantiles?|between|from|within|in\s+the\s+range|of)\s*$",
    re.I,
)
_NOT_ROUND_CITE_BEFORE_RE = re.compile(
    r"(?:\b(?:eq\.?|equations?|step|steps|table|figure|fig\.?|section|sec\.?|alg\.?|algorithm|item|case|part|point|line|eqs\.?|score|scores|value|values|range|scale|interval|ci|dim|dims|shape|batch|size|top|k|n|p|t|f)\s*$|[=+\-−×÷<>≤≥≈]\s*$)",
    re.I,
)

_MODEL_VERSION_RE = re.compile(
    r"\b(?:GPT|Qwen|Gemini|Claude|Llama|GLM|DeepSeek|Kimi|MiniMax|Doubao|ResNet|ViT|BERT|RoBERTa|T5|DeBERTa|YOLOv|Mistral|Phi|Gemma|Opus|Sonnet|Haiku|A100|H100|V100|RTX|TPUv)"
    r"(\s*[-–]\s*|\s+)([A-Za-z]?)(\d+(?:\.\d+)*(?:-[A-Za-z0-9.]+)?)(?![0-9])(\s*(?:%|pp\b|pts?\b|points?\b|ms\b|sec\b|min\b|hr\b|GB\b|MB\b|KB\b|TB\b|×))?",
    re.I,
)


def _strip_model_versions(text: str) -> str:
    """Strip model version identifiers ('GPT-4', 'Gemini 2.5', 'ResNet-50') WITHOUT swallowing scores ('GPT 77.0%')."""
    def _repl(m: re.Match) -> str:
        sep, prefix_ch, num_part, unit = m.group(1), m.group(2), m.group(3), m.group(4)
        # Never strip a number carrying an explicit metric/unit suffix like "GPT 77.0%" or "Llama 62.5 pp"
        if unit:
            return m.group(0)
        # For space-separated numbers without hyphen/letter prefix (e.g. "GPT 77.0"), reject plausible percentage scores (>=15)
        if "-" not in sep and "–" not in sep and not prefix_ch:
            lead = re.match(r"(\d+(?:\.\d+)?)", num_part)
            if lead and float(lead.group(1)) >= 15.0:
                return m.group(0)
        return " "
    return _MODEL_VERSION_RE.sub(_repl, text)

DATA_NUM_RE = re.compile(
    r"(?:[+\-−±~≈<>≤≥$])?\b\d+(?:,\d{3})*(?:\.\d+)?(?:[%×xXKkMmBb]|pp\b|pt\b|pts\b|ms\b|s\b|m\b|h\b|hr\b|GB\b|MB\b|KB\b|TB\b|×10[−\-]?\d+)?"
)

HYPHEN_COMPOUND_RE = re.compile(r"\b[a-z]{2,}(?:-[a-z]{2,}){1,3}\b")
STANDARD_HYPHENS = {
    "e-mail", "co-author", "co-authors", "re-run", "trade-off", "trade-offs",
    "so-called", "well-known", "follow-up", "up-to-date", "high-level", "low-level",
    "real-world", "end-to-end", "state-of-the-art", "large-scale", "fine-grained",
    "fine-tuning", "fine-tuned", "pre-training", "pre-trained", "long-term", "short-term",
    "open-source", "multi-task", "cross-domain", "hand-crafted", "self-supervised",
    "semi-supervised", "non-linear", "in-context", "zero-shot", "few-shot", "one-shot",
}

_TITLE_CASE_IGNORE_WORDS = {
    "Figure", "Figures", "Table", "Tables", "Section", "Sections", "Appendix", "Appendices",
    "Algorithm", "Equation", "Theorem", "Lemma", "Proposition", "Corollary", "Definition",
    "United", "States", "New", "York", "San", "Francisco", "North", "South", "East", "West",
    "January", "February", "March", "April", "May", "June", "July", "August", "September",
    "October", "November", "December", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
    "Google", "Microsoft", "Meta", "Amazon", "Apple", "OpenAI", "Anthropic", "DeepMind",
    "Stanford", "Berkeley", "Princeton", "Harvard", "Cambridge", "Oxford", "Carnegie", "Mellon",
    "Neural", "Information", "Processing", "Systems", "Machine", "Learning", "International",
    "Conference", "Association", "Computational", "Linguistics", "Computer", "Vision",
    "Large", "Language", "Model", "Models", "Deep", "Reinforcement", "Natural",
}
TITLE_CASE_PHRASE_RE = re.compile(r"\b([A-Z][a-z]{2,16}(?:[\s\-][A-Z][a-z]{2,16}){1,2})\b")
QUOTED_TERM_RE = re.compile(r"(?:“([^”]{3,36})”|\"([^\"]{3,36})\")")

_ITALIC_IGNORE = {
    "et al", "e.g", "i.e", "vs", "cf", "etc", "via", "per se", "ad hoc", "a priori",
    "a posteriori", "de facto", "in situ", "in vitro", "in vivo", "vice versa",
    "inter alia", "ceteris paribus", "mutatis mutandis", "true", "false", "yes", "no",
}

_COHERENCE_STOPWORDS = {
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were", "have",
    "has", "had", "not", "but", "our", "their", "they", "them", "these", "those", "which",
    "while", "when", "where", "what", "who", "how", "why", "can", "could", "may", "might",
    "will", "would", "should", "must", "also", "more", "most", "such", "than", "then",
    "into", "over", "under", "between", "through", "during", "before", "after", "above",
    "below", "each", "both", "some", "many", "much", "other", "another", "only", "same",
    "different", "first", "second", "third", "one", "two", "three", "using", "used", "use",
    "based", "shown", "show", "shows", "figure", "table", "section", "appendix", "paper",
    "however", "therefore", "thus", "hence", "moreover", "furthermore", "additionally",
    "specifically", "importantly", "notably", "finally", "overall", "because", "since",
    "although", "though", "whereas", "whether", "about", "across", "within", "without",
    "being", "been", "does", "did", "its", "all", "any", "per", "via",
}


def split_sentences(text: str) -> list[str]:
    """Sentence splitter robust to academic abbreviations (et al., e.g., i.e., Fig., vs., etc.)."""
    if not text.strip():
        return []
    protected = text
    for abbr in [
        r"\bet\s+al\.", r"\be\.g\.", r"\bi\.e\.", r"\bvs\.", r"\bFig\.", r"\bFigs\.",
        r"\bTab\.", r"\bSec\.", r"\bEq\.", r"\bEqs\.", r"\bApp\.", r"\bNo\.", r"\bVol\.",
        r"\bDr\.", r"\bProf\.", r"\bSt\.", r"\bcf\.", r"\bapprox\.", r"\bresp\.",
        r"\bmed\.", r"\bavg\.", r"\bmin\.", r"\bmax\.", r"\bstd\.", r"\bdiff\.",
        r"\busab\.", r"\breal\.", r"\bcont\.", r"\bunc\.", r"\bFin\.", r"\bMfg\.", r"\bTech\.",
        r"\bJan\.", r"\bFeb\.", r"\bMar\.", r"\bApr\.", r"\bAug\.", r"\bSep\.", r"\bOct\.", r"\bNov\.", r"\bDec\.",
    ]:
        protected = re.sub(abbr, lambda m: m.group(0).replace(".", "<PRD>"), protected)
    protected = re.sub(r"(\d)\.(\d)", r"\1<PRD>\2", protected)
    protected = re.sub(r"(\w)\.(py|json|jsonl|csv|md|sh|txt|pdf|yml|yaml|tex|bib|rs|go|ts|js)\b", r"\1<PRD>\2", protected)
    protected = re.sub(r"\b([A-Z])\.", r"\1<PRD>", protected)

    raw_sents = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'“§])", protected)
    out = []
    for s in raw_sents:
        s = s.replace("<PRD>", ".").strip()
        # Keep >=2-word sentences (closes the 2-word fragment flood exploit!) while dropping 1-word stubs
        if len(s.split()) >= 2 and any(c.isalpha() for c in s):
            out.append(s)
    return out


def _round_citations(text):
    # Infer numeric citation style only from grouped evidence, never a lone equation.
    return bool(re.search(r"\(\s*\d{1,3}\s*(?:;\s*|\)\s*\(\s*)\d{1,3}\s*[;)]", text))


def analyze_citations_in_text(
    text: str,
    citation_style: str,
    max_ref_num: int = 120,
    ref_numbers: set[int] | None = None,
    natbib_num_style: str = "",
) -> tuple[str, int, int, list[int], int]:
    """Strip citations and return (cleaned_text, n_inst, n_groups, group_sizes, n_narrative_groups)."""
    n_inst = 0
    n_groups = 0
    group_sizes: list[int] = []
    n_narrative = 0

    if citation_style == "numbered":
        # Respect exact parsed bibliography numbers when available (closes '[38]' in a 36-ref bib!)
        ref_cap = max_ref_num if max_ref_num >= 5 else 75
        def _repl_num(m: re.Match, is_round: bool = False) -> str:
            nonlocal n_inst, n_groups, n_narrative
            before = m.string[max(0, m.start() - 35):m.start()]
            if _NOT_NUM_CITE_BEFORE_RE.search(before):
                return m.group(0)
            if is_round and _NOT_ROUND_CITE_BEFORE_RE.search(before):
                return m.group(0)
            inner = m.group(0)[1:-1]
            nums_in = [int(x) for x in re.findall(r"\d+", inner)]
            if not nums_in or any(v > ref_cap or v == 0 for v in nums_in):
                return m.group(0)
            if ref_numbers and len(ref_numbers) >= 8 and any(v not in ref_numbers for v in nums_in):
                return m.group(0)
            if len(nums_in) >= 3 and min(nums_in) >= 50 and nums_in != sorted(nums_in):
                return m.group(0)
            cnt = 0
            for part in re.split(r"\s*[,;]\s*", inner):
                rm = re.fullmatch(r"(\d+)\s*[–\-]\s*(\d+)", part.strip())
                if rm:
                    a, b = int(rm.group(1)), int(rm.group(2))
                    cnt += max(1, min(20, b - a + 1))
                elif re.fullmatch(r"\d+", part.strip()):
                    cnt += 1
            if cnt > 0:
                n_groups += 1
                n_inst += cnt
                group_sizes.append(cnt)
                if re.search(r"(?:et\s+al\.|[A-Z][a-z]{2,}(?:\s+and\s+[A-Z][a-z]{2,})?)\s*$", before):
                    n_narrative += 1
                return " "
            return m.group(0)
        cleaned = NUM_CITE_RE.sub(lambda m: _repl_num(m, False), text)
        if natbib_num_style == "round" or (not natbib_num_style and _round_citations(text)):
            cleaned = ROUND_NUM_CITE_RE.sub(lambda m: _repl_num(m, True), cleaned)
    else:
        _ay_sub_re = re.compile(
            r"(?:(?:e\.g\.|see|cf\.)[,\s]+)?[A-Z][A-Za-z'\-]{1,22}(?:\s+et\s+al\.|\s+(?:and|&)\s+[A-Z][A-Za-z'\-]{1,22})?,?\s*(?:19[6-9]\d|20[0-2]\d)[a-z]?(?:\s*,\s*(?:19[6-9]\d|20[0-2]\d)[a-z]?)*"
        )
        def _repl_ay(m: re.Match) -> str:
            nonlocal n_inst, n_groups, n_narrative
            inner = m.group(0)[1:-1]
            years = re.findall(r"\b(?:19[6-9]\d|20[0-2]\d)[a-z]?\b", inner)
            if not years:
                return m.group(0)
            if re.search(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|UTC)\b", inner):
                return m.group(0)
            is_bare_year = bool(re.fullmatch(r"\s*(?:19[6-9]\d|20[0-2]\d)[a-z]?(?:\s*[,;]\s*(?:19[6-9]\d|20[0-2]\d)[a-z]?)*\s*", inner))
            before = text[max(0, m.start() - 40):m.start()]
            if is_bare_year:
                if not re.search(r"(?:et\s+al\.|[A-Z][A-Za-z\-]{2,}(?:\s+(?:and|&)\s+[A-Z][A-Za-z\-]{2,})?)\s*$", before):
                    return m.group(0)
                n_narrative += 1
                n_groups += 1
                n_inst += len(years)
                group_sizes.append(len(years))
                return " "
            # Must contain a real capitalized author surname before the year (rejects "(81, 73, 54 in 2021)")
            sub_hits = list(_ay_sub_re.finditer(inner))
            if not sub_hits:
                return m.group(0)
            # Strip ONLY the citation substrings inside parens so "(81%, 73% in Smith et al., 2020)" keeps "81%, 73%"!
            stripped_inner = _ay_sub_re.sub(" ", inner)
            cnt = sum(len(re.findall(r"\b(?:19[6-9]\d|20[0-2]\d)[a-z]?\b", sh.group(0))) for sh in sub_hits)
            n_groups += 1
            n_inst += cnt
            group_sizes.append(cnt)
            if re.search(r"\d", stripped_inner):
                return "(" + re.sub(r"\s+", " ", stripped_inner).strip(" ;,") + ")"
            return " "
        cleaned = PAREN_CITE_RE.sub(_repl_ay, text)

    # Also support alphanumeric bracket citations like [DMNS06] or [Vas17, Dev19] (common in theory/ICLR/NeurIPS!)
    _alpha_cite_re = re.compile(r"(?<!\w)\[\s*[A-Z][A-Za-z+]{1,7}\d{2}[a-z]?(?:\s*[,;]\s*[A-Z][A-Za-z+]{1,7}\d{2}[a-z]?)*\s*\]")
    def _repl_alpha(m: re.Match) -> str:
        nonlocal n_inst, n_groups
        items = re.findall(r"[A-Z][A-Za-z+]{1,7}\d{2}[a-z]?", m.group(0))
        if not items:
            return m.group(0)
        n_groups += 1
        n_inst += len(items)
        group_sizes.append(len(items))
        return " "
    cleaned = _alpha_cite_re.sub(_repl_alpha, cleaned)
    return cleaned, n_inst, n_groups, group_sizes, n_narrative


def strip_citations_for_num_count(text: str, citation_style: str, max_ref_num: int = 120, ref_numbers: set[int] | None = None, natbib_num_style: str = "") -> tuple[str, int, int]:
    """Backwards-compatible wrapper returning (cleaned_text, n_cite_instances, n_cite_groups)."""
    cleaned, n_inst, n_groups, _, _ = analyze_citations_in_text(
        text, citation_style, max_ref_num=max_ref_num, ref_numbers=ref_numbers, natbib_num_style=natbib_num_style
    )
    return cleaned, n_inst, n_groups


def count_data_numbers(text: str, citation_style: str, max_ref_num: int = 120, ref_numbers: set[int] | None = None, natbib_num_style: str = "") -> list[str]:
    """Extract data-carrying numbers from prose (including spelled-out percentages/decimals; excluding cites/refs/models)."""
    t, _, _ = strip_citations_for_num_count(text, citation_style, max_ref_num=max_ref_num, ref_numbers=ref_numbers, natbib_num_style=natbib_num_style)
    t = STRUCT_REF_RE.sub(" ", t)
    t = _strip_model_versions(t)
    t = re.sub(r"\b(?:19[89]\d|20[0-2]\d)\b", " ", t)
    t = re.sub(r"(?:^|\s)\([1-9]\)(?=\s)", " ", t)
    nums = [n for n in DATA_NUM_RE.findall(t) if re.search(r"\d", n)]
    # Also count spelled-out multi-digit / decimal percentages/quantities (blocks "twenty-four percent" hack)
    spelled = SPELLED_NUM_RE.findall(t)
    nums.extend(spelled)
    return nums


def _normalize_nontrivial_nums(nums: list[str]) -> list[str]:
    """Normalize numeric tokens to bare decimals or integers >=11 (for prose-vs-table echo matching)."""
    out = []
    for n in nums:
        m = re.search(r"\d+(?:,\d{3})*(?:\.\d+)?", n)
        if not m:
            continue
        clean = m.group(0).replace(",", "")
        if "." in clean:
            out.append(clean)
        else:
            try:
                iv = int(clean)
                if iv >= 11 and not (1985 <= iv <= 2030):
                    out.append(clean)
            except ValueError:
                pass
    return out


def count_sentence_concepts(sent: str, citation_style: str, para_mono_tokens: set[str] | None = None) -> list[str]:
    """Count distinct cognitive concept/term units packed into a single sentence.

    Combines (with span deduplication):
      - Non-standard acronyms
      - Non-standard hyphenated compound modifiers/terms
      - Code identifiers & monospace tokens present in this sentence
      - Mid-sentence multi-word Title-Case coined phrases
      - Short quoted concept phrases
      - Substantive non-citation parentheticals
    """
    s, _, _ = strip_citations_for_num_count(sent, citation_style)
    s = STRUCT_REF_RE.sub(" ", s)
    s = _MODEL_VERSION_RE.sub(" ", s)

    paren_units: list[str] = []
    spans: list[tuple[int, int, str]] = []

    # 1. Substantive non-citation parentheticals (counted separately so enclosing parens never hide inner acronyms/code!)
    for m in re.finditer(r"\([^()]{6,220}\)", s):
        txt = m.group(0)
        if _PURE_REF_PAREN_RE.search(txt + "."):
            continue
        paren_units.append(f"paren:{txt[:28]}")

    # 2. Short quoted concepts
    for m in QUOTED_TERM_RE.finditer(s):
        qt = (m.group(1) or m.group(2) or "").strip()
        if 1 <= len(qt.split()) <= 4 and any(c.isalpha() for c in qt):
            spans.append((m.start(), m.end(), f"quote:{qt.lower()}"))

    # 3. Code identifiers
    for m in CODE_IDENT_RE.finditer(s):
        tok = m.group(0).strip()
        if tok not in CODE_IDENT_IGNORE and not re.fullmatch(r"[a-z]+=[0-9]+", tok):
            spans.append((m.start(), m.end(), f"code:{tok}"))

    # 4. Monospace tokens from paragraph that appear inside this sentence
    if para_mono_tokens:
        for mt in para_mono_tokens:
            if len(mt) >= 3 and mt in s:
                idx = s.find(mt)
                spans.append((idx, idx + len(mt), f"mono:{mt}"))

    # 5. Non-standard acronyms (2-7 uppercase letters)
    for m in re.finditer(r"\b([A-Z]{2,7}[0-9]?s?)\b", s):
        tok = m.group(1)
        base = tok[:-1] if tok.endswith("s") and len(tok) >= 3 and tok[:-1].isupper() else tok
        if base in STANDARD_ACRONYMS or tok in STANDARD_ACRONYMS:
            continue
        if len(base) >= 5 and re.search(r"[AEIOU]", base) and not re.search(r"[0-9]", base):
            continue
        spans.append((m.start(), m.end(), f"acr:{base}"))

    # 6. Non-standard hyphenated compounds
    for m in HYPHEN_COMPOUND_RE.finditer(s):
        h = m.group(0).lower()
        if h not in STANDARD_HYPHENS:
            spans.append((m.start(), m.end(), f"hyph:{h}"))

    # 7. Mid-sentence multi-word Title-Case coined phrases (offset >= 8 skips sentence-initial word)
    for m in TITLE_CASE_PHRASE_RE.finditer(s):
        if m.start() < 8:
            continue
        ph = m.group(1)
        words = re.split(r"[\s\-]+", ph)
        if any(w in _TITLE_CASE_IGNORE_WORDS for w in words):
            continue
        spans.append((m.start(), m.end(), f"term:{ph.lower()}"))

    # Deduplicate overlapping inner spans (without allowing parens to mask inner acronyms/code!)
    spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    kept: list[str] = list(paren_units)
    seen_keys: set[str] = set(paren_units)
    last_end = -1
    for st, en, key in spans:
        if st < last_end:
            continue
        if key in seen_keys:
            continue
        seen_keys.add(key)
        kept.append(key)
        last_end = en
    return kept


def compute_mattr(words: list[str], window: int = 100) -> float:
    """Moving-Average Type-Token Ratio (length-independent lexical diversity)."""
    w = [x.lower() for x in words if x.isalpha() and len(x) >= 2]
    if len(w) < window:
        return len(set(w)) / max(1, len(w))
    counts = collections.Counter(w[:window])
    uniq = len(counts)
    total_ttr = uniq / window
    n_win = 1
    for i in range(window, len(w)):
        out_w = w[i - window]
        in_w = w[i]
        counts[out_w] -= 1
        if counts[out_w] == 0:
            del counts[out_w]
            uniq -= 1
        if counts[in_w] == 0:
            uniq += 1
        counts[in_w] += 1
        total_ttr += uniq / window
        n_win += 1
    return total_ttr / n_win


def find_acronyms_and_definitions(full_text: str) -> tuple[set[str], list[dict[str, Any]]]:
    """Find non-standard ALL-CAPS acronyms (2-7 chars) and whether first use is explained."""
    seen: set[str] = set()
    unexplained: list[dict[str, Any]] = []
    for m in re.finditer(r"\b([A-Z]{2,7}[0-9]?s?)\b", full_text):
        tok = m.group(1)
        base = tok[:-1] if tok.endswith("s") and len(tok) >= 3 and tok[:-1].isupper() else tok
        if base in STANDARD_ACRONYMS or tok in STANDARD_ACRONYMS:
            continue
        if len(base) < 2 or not any(c.isalpha() for c in base):
            continue
        if len(base) >= 5 and re.search(r"[AEIOU]", base) and not re.search(r"[0-9]", base):
            continue
        if base in seen:
            continue
        seen.add(base)
        pos = m.start()
        before = full_text[max(0, pos - 140):pos]
        after = full_text[m.end():min(len(full_text), m.end() + 140)]
        is_defined = False
        if before.rstrip().endswith("(") and re.match(r"^(?:-[A-Za-z0-9\-]{1,20})?\s*\)", after):
            is_defined = True
        elif re.match(r"^\s*\([A-Z][a-z]+", after):
            is_defined = True
        elif re.match(r"^\s*(?:,\s*(?:a|an|the|which|denoting|defined)\b|\s+(?:is|are|stands\s+for|denotes|refers\s+to)\b)", after, re.I):
            is_defined = True
        elif re.search(r"(?:19|20)\d\d\)|\s*\[\d+\]", after[:45]):
            is_defined = True
        if not is_defined:
            snippet = full_text[max(0, pos - 40):min(len(full_text), m.end() + 50)].strip()
            unexplained.append({"acronym": base, "context": snippet})
    return seen, unexplained


def compute_paragraph_coherence(main_paras: list[Paragraph], scores=None) -> tuple[float, float, list[dict[str, Any]]]:
    """Compute TF-IDF adjacent-sentence cosine similarity inside each >=2-sentence paragraph.

    Including >=2-sentence paragraphs closes the 'shrink every paragraph to 2 sentences' hack.
    Returns (mean_coherence, jumpy_para_pct, top_jumpy_samples).
    """
    para_sents: list[tuple[Paragraph, list[list[str]]]] = []
    df: collections.Counter[str] = collections.Counter()
    total_sents = 0

    for p in main_paras:
        sents = split_sentences(p.text)
        if len(sents) < 2:
            continue
        tok_sents = []
        for s in sents:
            toks = [
                w.lower() for w in re.findall(r"[A-Za-z]{3,20}", s)
                if w.lower() not in _COHERENCE_STOPWORDS
            ]
            tok_sents.append(toks)
            for wt in set(toks):
                df[wt] += 1
            total_sents += 1
        para_sents.append((p, tok_sents))

    if not para_sents or total_sents < 2:
        return float("nan"), 0.0, []

    idf = {w: math.log((total_sents + 1.0) / (c + 1.0)) + 1.0 for w, c in df.items()}

    def _tfidf_cos(a: list[str], b: list[str]) -> float:
        if not a or not b:
            return 0.0
        ca = collections.Counter(a)
        cb = collections.Counter(b)
        dot = sum((ca[w] * idf.get(w, 1.0)) * (cb[w] * idf.get(w, 1.0)) for w in (set(ca) & set(cb)))
        if dot <= 0.0:
            return 0.0
        na = math.sqrt(sum((v * idf.get(w, 1.0)) ** 2 for w, v in ca.items()))
        nb = math.sqrt(sum((v * idf.get(w, 1.0)) ** 2 for w, v in cb.items()))
        return dot / max(1e-9, na * nb)

    para_scores: list[float] = []
    jumpy: list[dict[str, Any]] = []
    for p, ts in para_sents:
        sims = [_tfidf_cos(ts[i], ts[i + 1]) for i in range(len(ts) - 1)]
        m_sim = float(np.mean(sims))
        para_scores.append(m_sim)
        if scores is not None:
            scores[id(p)] = m_sim
        if m_sim < 0.05:
            jumpy.append({
                "section": p.section, "page": p.page_start,
                "coherence": round(m_sim, 3), "n_sents": len(ts),
                "quote": p.text[:160],
            })

    jumpy.sort(key=lambda d: d["coherence"])
    return round(float(np.mean(para_scores)), 4), round(len(jumpy) / max(1, len(para_scores)) * 100.0, 2), jumpy[:8]


def analyze_reference_lineage(ref_entries: list[str], ref_raw_text: str) -> dict[str, Any]:
    """Compute reference age distribution, classic (>=5yr) share, arXiv preprint %, and web-only %."""
    entries = ref_entries if len(ref_entries) >= 5 else [ln for ln in ref_raw_text.splitlines() if len(ln.strip()) > 20]
    if not entries:
        return {
            "ref_median_age_yrs": float("nan"),
            "ref_classic_5yr_pct": float("nan"),
            "ref_arxiv_pct": float("nan"),
            "ref_web_only_pct": float("nan"),
        }

    venue_pat = re.compile(
        r"\b(?:proceedings|conference|journal|transactions|workshop|symposium|advances|annual|international|"
        r"acl|emnlp|naacl|neurips|nips|icml|iclr|cvpr|iccv|eccv|aaai|osdi|nsdi|sosp|sigcomm|sigir|kdd|"
        r"the\s+web\s+conference|www\s*(?:20\d\d|'\d\d)|"
        r"ieee|acm|usenix|springer|nature|science|jmlr|tacl|arxiv|corr|preprint|press|mit\s+press)\b",
        re.I,
    )
    years: list[int] = []
    n_arxiv = 0
    n_web_only = 0
    for e in entries:
        # Prefer explicit publication year in (1950..2027)
        ym = re.findall(r"(?:^|[\s,(])((?:19[5-9]\d|20[0-2]\d))[a-z]?(?=[\s.,;)\]])", e)
        if ym:
            # Usually the publication year is the last or only plausible year (exclude page numbers already excluded by 1950..2029)
            cand_yrs = [int(y) for y in ym if 1950 <= int(y) <= 2027]
            if cand_yrs:
                years.append(cand_yrs[-1])
        else:
            # Fallback to arXiv:YYMM
            am = re.search(r"arxiv[:\s]*(\d{2})(?:0[1-9]|1[0-2])\.\d{4,5}", e, re.I)
            if am:
                yy = int(am.group(1))
                yr = 2000 + yy if yy <= 29 else 1900 + yy
                years.append(yr)
        is_arxiv = bool(re.search(r"\b(?:arxiv|corr|preprint)\b", e, re.I))
        if is_arxiv:
            n_arxiv += 1
        has_url = bool(re.search(r"https?://|github\.com|gitlab\.com|huggingface\.co", e, re.I))
        if has_url and not venue_pat.search(e):
            n_web_only += 1

    n_ent = max(1, len(entries))
    if len(years) >= 5:
        # Anchor year = 95th percentile (robust against 1 typo year like 2029)
        anchor_yr = int(round(float(np.percentile(years, 95))))
        ages = [max(0, anchor_yr - y) for y in years]
        med_age = round(float(np.median(ages)), 2)
        classic_pct = round(sum(1 for a in ages if a >= 5) / len(ages) * 100.0, 2)
    else:
        med_age = float("nan")
        classic_pct = float("nan")

    return {
        "ref_median_age_yrs": med_age,
        "ref_classic_5yr_pct": classic_pct,
        "ref_arxiv_pct": round(n_arxiv / n_ent * 100.0, 2),
        "ref_web_only_pct": round(n_web_only / n_ent * 100.0, 2),
    }


def extract_text_metrics(paper: ParsedPaper, tex_proj: Any = None) -> dict[str, Any]:
    """Compute all deterministic statistical metrics + concrete diagnostic evidence for one ParsedPaper."""
    natbib_num_style = getattr(tex_proj, "natbib_num_style", "") if tex_proj else ""
    main_paras = [p for p in paper.paragraphs if p.zone == "main_core"]
    main_text = " ".join(p.text for p in main_paras)
    if not natbib_num_style and paper.citation_style == "numbered" and _round_citations(main_text):
        natbib_num_style = "round"
    main_words = re.findall(r"[A-Za-z0-9]+(?:['\-][A-Za-z0-9]+)*", main_text)
    n_main_words = max(1, len(main_words))
    n_main_chars = max(1, sum(p.total_chars for p in main_paras))

    abs_text = paper.abstract_text
    abs_words = re.findall(r"[A-Za-z0-9]+(?:['\-][A-Za-z0-9]+)*", abs_text)
    n_abs_words = len(abs_words)

    intro_paras = [p for p in main_paras if re.search(r"\bintroduction\b|^1\.?\s", p.section, re.I)]
    intro_text = " ".join(p.text for p in intro_paras)
    n_intro_words = max(1, len(re.findall(r"[A-Za-z0-9]+", intro_text)))

    # --- Group A: Numbers & Burstiness ---
    _mref = paper.n_references if paper.n_references >= 5 else 120
    abs_nums = count_data_numbers(abs_text, paper.citation_style, max_ref_num=_mref, ref_numbers=paper.ref_numbers, natbib_num_style=natbib_num_style)
    body_nums = count_data_numbers(main_text, paper.citation_style, max_ref_num=_mref, ref_numbers=paper.ref_numbers, natbib_num_style=natbib_num_style)
    intro_nums = count_data_numbers(intro_text, paper.citation_style, max_ref_num=_mref, ref_numbers=paper.ref_numbers, natbib_num_style=natbib_num_style)

    sent_meta = []  # (section, page, sent_text, n_nums, n_words, concepts_list, def_hits)
    for p in main_paras:
        p_mono = set(p.mono_tokens)
        for s in split_sentences(p.text):
            sn = count_data_numbers(s, paper.citation_style, max_ref_num=_mref, ref_numbers=paper.ref_numbers, natbib_num_style=natbib_num_style)
            sw = len(re.findall(r"[A-Za-z0-9]+", s))
            concepts = count_sentence_concepts(s, paper.citation_style, p_mono)
            dhits = [m.group(0) for m in DEFENSIVE_HEDGE_RE.finditer(s)]
            sent_meta.append((p.section, p.page_start, s, len(sn), sw, concepts, dhits))

    sent_num_counts = [x[3] for x in sent_meta] if sent_meta else [0]
    sent_word_counts = [x[4] for x in sent_meta] if sent_meta else [0]
    sent_concept_counts = [len(x[5]) for x in sent_meta] if sent_meta else [0]

    para_num_counts = []
    para_word_counts = []
    para_bursts = []
    for p in main_paras:
        pn = len(count_data_numbers(p.text, paper.citation_style, max_ref_num=_mref, ref_numbers=paper.ref_numbers, natbib_num_style=natbib_num_style))
        pw = len(re.findall(r"[A-Za-z0-9]+", p.text))
        para_num_counts.append(pn)
        para_word_counts.append(pw)
        if pn >= 10:
            para_bursts.append({
                "section": p.section, "page": p.page_start, "n_nums": pn,
                "n_words": pw, "quote": p.text[:160],
            })

    sent_bursts = [
        {"section": sec, "page": pg, "n_nums": nn, "quote": st[:180]}
        for (sec, pg, st, nn, _, _, _) in sent_meta if nn >= 4
    ]
    sent_bursts.sort(key=lambda d: -d["n_nums"])
    para_bursts.sort(key=lambda d: -d["n_nums"])

    concept_overloads = [
        {"section": sec, "page": pg, "n_concepts": len(con), "concepts": con[:8], "quote": st[:180]}
        for (sec, pg, st, _, _, con, _) in sent_meta if len(con) >= 4
    ]
    concept_overloads.sort(key=lambda d: -d["n_concepts"])

    defensive_sents = [
        {"section": sec, "page": pg, "cues": dh[:4], "quote": st[:180]}
        for (sec, pg, st, _, _, _, dh) in sent_meta if dh
    ]
    total_defensive_hits = sum(len(x[6]) for x in sent_meta)

    # --- Group B: Terms, Coined/One-Off Concepts, Code Primitives, Synonym Cycling, Parens ---
    mono_chars = sum(p.mono_chars for p in main_paras)
    mono_tokens = [tok for p in main_paras for tok in p.mono_tokens]
    inline_bold_chars = sum(p.inline_bold_chars for p in main_paras)
    inline_bold_phrases = [ph for p in main_paras for ph in p.inline_bold_phrases]
    raw_idents = [m.group(0).strip() for m in CODE_IDENT_RE.finditer(main_text)]
    code_idents = [x for x in raw_idents if x not in CODE_IDENT_IGNORE and not re.fullmatch(r"[a-z]+=[0-9]+", x)]

    acronyms, unexplained_acronyms = find_acronyms_and_definitions(main_text)
    hyphens = [h.lower() for h in HYPHEN_COMPOUND_RE.findall(main_text) if h.lower() not in STANDARD_HYPHENS]

    main_no_cites, total_cite_inst, total_cite_groups, cite_group_sizes, n_narrative_cites = analyze_citations_in_text(
        main_text, paper.citation_style, max_ref_num=_mref, ref_numbers=paper.ref_numbers, natbib_num_style=natbib_num_style
    )
    _, intro_cite_inst, _, _, _ = analyze_citations_in_text(
        intro_text, paper.citation_style, max_ref_num=_mref, ref_numbers=paper.ref_numbers, natbib_num_style=natbib_num_style
    )

    non_cite_parens = [m.group(0) for m in re.finditer(r"\([^()]{2,220}\)", main_no_cites)]
    substantive_parens = [p for p in non_cite_parens if not re.fullmatch(r"\([a-zA-Z0-9]{1,2}\)", p)]
    paren_chars = sum(len(p) for p in substantive_parens)

    # Coined/marked concept terms & one-off ("hapax") term rate
    coined_term_set: set[str] = set()
    for a in acronyms:
        coined_term_set.add(a)
    # Mid-sentence Title-Case coined phrases
    for _, _, st, _, _, _, _ in sent_meta:
        for m in TITLE_CASE_PHRASE_RE.finditer(st):
            if m.start() < 8:
                continue
            ph = m.group(1)
            ws = re.split(r"[\s\-]+", ph)
            if not any(w in _TITLE_CASE_IGNORE_WORDS for w in ws):
                coined_term_set.add(ph.lower())
    # Short quoted phrases & short inline italic phrases
    for m in QUOTED_TERM_RE.finditer(main_no_cites):
        qt = (m.group(1) or m.group(2) or "").strip()
        if 1 <= len(qt.split()) <= 4 and any(c.isalpha() for c in qt) and len(qt) >= 4:
            coined_term_set.add(qt.lower())
    for p in main_paras:
        for ip in p.italic_phrases:
            ipl = ip.lower().strip(".")
            if ipl not in _ITALIC_IGNORE and any(c.isalpha() for c in ipl) and len(ipl) >= 4:
                coined_term_set.add(ipl)

    main_text_lower = main_no_cites.lower()
    oneoff_terms: list[str] = []
    for term in sorted(coined_term_set):
        if term.isupper():
            cnt = len(re.findall(r"\b" + re.escape(term) + r"s?\b", main_no_cites))
        else:
            cnt = main_text_lower.count(term)
        if cnt <= 2:
            oneoff_terms.append(term)

    # --- Group C: Figures, Tables, Prose-Table Echo, Table Geometry/Colors/Abbrs & Figure Internal Stats ---
    main_caps = [c for c in paper.captions if c.zone == "main_core"]
    main_fig_caps = [c for c in main_caps if c.kind == "figure"]
    main_tab_caps = [c for c in main_caps if c.kind == "table"]
    main_tables = [t for t in paper.tables if t.zone == "main_core" and t.n_cells >= 4]
    main_fig_regions = [fr for fr in paper.figure_regions if fr.zone == "main_core" and fr.n_words >= 5]

    cap_words = [len(re.findall(r"[A-Za-z0-9]+", c.text)) for c in main_caps]
    cap_nums = [len(count_data_numbers(c.text, paper.citation_style)) for c in main_caps]
    fig_subpanels = [len(set(re.findall(r"\(([a-h])\)", c.text))) for c in main_fig_caps]
    cap_dim_counts = [metric_dimension_profile(c.text)[0] for c in main_caps]
    cap_dim_entropies = [metric_dimension_profile(c.text)[1] for c in main_caps]

    # Prose-to-table number duplication rate
    table_num_set: set[str] = set()
    for t in main_tables:
        table_num_set.update(t.numeric_values)
    prose_nontriv_nums = _normalize_nontrivial_nums(body_nums)
    echoed_unique = table_num_set & set(prose_nontriv_nums) if table_num_set else set()
    prose_echo_occ = sum(1 for n in prose_nontriv_nums if n in table_num_set) if table_num_set else 0
    table_num_echo_pct = round(len(echoed_unique) / len(table_num_set) * 100.0, 2) if table_num_set else float("nan")
    prose_table_echo_per_1000w = round(prose_echo_occ / n_main_words * 1000.0, 2) if table_num_set else float("nan")

    # Table metric dimension heterogeneity, geometry, colors, spacing & truncated dot-abbreviations
    tab_dim_counts = [metric_dimension_profile(t.header_text + " " + t.cell_text)[0] for t in main_tables if t.cell_text]
    tab_dim_ents = [metric_dimension_profile(t.header_text + " " + t.cell_text)[1] for t in main_tables if t.cell_text]
    tab_font_ratios = [t.med_font_size / max(1.0, paper.body_size) for t in main_tables if t.med_font_size > 0]
    tab_row_spacings = [t.row_spacing_ratio for t in main_tables if t.row_spacing_ratio > 0]
    tab_col_gaps = [t.col_gap_p25_ratio for t in main_tables if t.col_gap_p25_ratio > 0]
    tab_hdr_dot_pcts = []
    tab_cell_dot_pcts = []
    tab_dot_abbr_details = []
    tab_cell_words_all = []
    tab_row_paren_max_words = 0
    table_long_row_parens: list[dict[str, Any]] = []
    for t in main_tables:
        if t.header_cells:
            h_dots = [find_truncated_dot_abbrs(c) for c in t.header_cells]
            n_h_dot = sum(1 for x in h_dots if x)
            tab_hdr_dot_pcts.append(n_h_dot / len(t.header_cells) * 100.0)
            flat_h = [tok for sub in h_dots for tok in sub]
            if flat_h:
                tab_dot_abbr_details.append({"table": t.caption_num, "page": t.page, "header_dots": sorted(set(flat_h))})
        if t.all_text_cells:
            n_c_dot = sum(1 for c in t.all_text_cells if find_truncated_dot_abbrs(c))
            tab_cell_dot_pcts.append(n_c_dot / len(t.all_text_cells) * 100.0)
            for c in t.all_text_cells:
                tab_cell_words_all.append(len(re.findall(r"\b[A-Za-z]{2,}\b", c)))
    for t in paper.tables:
        if t.zone not in ("main_core", "appendix") or t.n_cells < 4:
            continue
        for rl in getattr(t, "row_labels", []):
            for pm in re.finditer(r"\(([^()]{3,160})\)", rl):
                pwords = re.findall(r"[A-Za-z]+", pm.group(1))
                nw = len(pwords)
                if t.zone == "main_core" and nw > tab_row_paren_max_words:
                    tab_row_paren_max_words = nw
                if nw >= 4:
                    table_long_row_parens.append({
                        "table": prefix(t) + f"Table {t.caption_num}" if t.caption_num else f"Table (p.{t.page})",
                        "page": t.page,
                        "paren_words": nw,
                        "quote": rl[:140],
                    })
    table_row_paren_max_words_val = float(tab_row_paren_max_words) if main_tables else np.nan
    tab_cell_words_mean = round(float(np.mean(tab_cell_words_all)), 2) if tab_cell_words_all else np.nan
    tab_long_cell_pct = round(sum(1 for w in tab_cell_words_all if w >= 6) / len(tab_cell_words_all) * 100.0, 2) if tab_cell_words_all else np.nan
    cap_word_share_pct = round(sum(cap_words) / max(1, n_main_words + sum(cap_words)) * 100.0, 2) if cap_words else 0.0

    # Figure region text/number/dot-abbr averages (PDF-apples-to-apples across pre-2022 corpus)
    fig_words_mean = round(float(np.mean([fr.n_words for fr in main_fig_regions])), 1) if main_fig_regions else np.nan
    fig_nums_mean = round(float(np.mean([fr.n_numbers for fr in main_fig_regions])), 1) if main_fig_regions else np.nan
    fig_dot_abbr_mean = round(float(np.mean([len(fr.dot_abbrs) for fr in main_fig_regions])), 2) if main_fig_regions else np.nan

    # --- Group D: Citation Health & Lineage ---
    sec_paras: dict[str, list[Paragraph]] = collections.defaultdict(list)
    for p in main_paras:
        sec_paras[p.section].append(p)
    top_secs: dict[str, str] = collections.defaultdict(str)
    top_sec_titles: dict[str, str] = {}
    for sec, ps in sec_paras.items():
        m = re.match(r"^(\d+)", sec)
        key = f"Sec {m.group(1)}" if m else sec
        top_secs[key] += " " + " ".join(p.text for p in ps)
        if key not in top_sec_titles or re.match(r"^\d+\.?\s+[A-Za-z]", sec):
            top_sec_titles[key] = sec

    non_concl_secs = [
        (k, v) for k, v in top_secs.items()
        if not re.search(r"conclusion|summary|discussion", top_sec_titles.get(k, k), re.I) and len(v.split()) >= 120
    ]
    zero_cite_secs = 0
    for k, v in non_concl_secs:
        _, ci, _ = strip_citations_for_num_count(v, paper.citation_style, max_ref_num=_mref, ref_numbers=paper.ref_numbers, natbib_num_style=natbib_num_style)
        if ci == 0:
            zero_cite_secs += 1

    ref_lineage = analyze_reference_lineage(paper.ref_entries, paper.ref_raw_text)
    cite_laundry_pct = round(
        sum(1 for sz in cite_group_sizes if sz >= 4) / max(1, len(cite_group_sizes)) * 100.0, 2
    ) if cite_group_sizes else 0.0
    cite_max_grp = int(max(cite_group_sizes)) if cite_group_sizes else 0
    narrative_cite_pct = round(n_narrative_cites / max(1, total_cite_groups) * 100.0, 2) if total_cite_groups else 0.0

    # Citation concentration (re-citation of core works) & Related-Work quarantine (#57/#58)
    _num_br_re = re.compile(r"\[(\d+(?:\s*[-–,;]\s*\d+)*)\]")
    _num_round_re = re.compile(r"(?<!\w)\((\d+(?:\s*[-–,;]\s*\d+)*)\)")
    _ay_item_re = re.compile(
        r"([A-Z][A-Za-z'\-]{1,20}(?:\s+(?:et\s+al\.?|and\s+[A-Z][A-Za-z'\-]{1,20}|&\s+[A-Z][A-Za-z'\-]{1,20}))?)"
        r"[\s,]*(?:[\(\[]|,?\s*)((?:19|20)\d{2}[a-z]?)\b"
    )
    _ay_stop = {
        "in", "on", "at", "by", "from", "since", "until", "after", "before", "during",
        "between", "around", "table", "figure", "fig", "section", "sec", "appendix",
        "year", "years", "version", "release", "dataset", "benchmark", "challenge",
        "workshop", "conference", "acl", "emnlp", "iclr", "icml", "neurips", "cvpr",
        "aaai", "naacl", "iccv", "eccv", "osdi", "sosp", "nsdi", "sigcomm", "feb",
        "jan", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
        "the", "and", "for", "with", "that", "this", "over", "under", "into",
    }
    _rw_head_re = re.compile(r"\b(?:related\s+works?|prior\s+works?|background\s+and\s+related|literature\s+review)\b", re.I)
    _max_ref = paper.n_references if paper.n_references >= 5 else 120
    _valid_ref_nums = paper.ref_numbers if (paper.ref_numbers and len(paper.ref_numbers) >= 8) else set()
    # Keep the existing count fallback for an unnumbered primary list.
    # Supplementary lists can have gaps or restart their numbering.
    appendix_numbers = (_valid_ref_nums or set(range(1, paper.n_references + 1))) | paper.supplementary_ref_numbers
    _num_ev, _ay_ev = [], []
    # Keep each population independent. Caption and supplement citations
    # must never change the main prose denominator or its strict decision.
    citation_totals = collections.Counter()
    absent_entries = collections.defaultdict(list)
    _num_patterns = [(_num_br_re, False)] + ([(_num_round_re, True)] if natbib_num_style == "round" else [])
    for p in spot_blocks(paper):
        scope = (p.zone, getattr(p, "caption", False))
        psec = p.section or "0"
        ptxt = p.text or ""
        for _pat_n, _is_rnd in _num_patterns:
            for m in _pat_n.finditer(ptxt):
                before_b = ptxt[max(0, m.start() - 35):m.start()]
                if _NOT_NUM_CITE_BEFORE_RE.search(before_b):
                    continue
                if _is_rnd and _NOT_ROUND_CITE_BEFORE_RE.search(before_b):
                    continue
                parts = [x.strip() for x in re.split("[,;]", m.group(1))]
                ids, ok_b = [], True
                for part in parts:
                    if "-" in part or "–" in part:
                        ab = re.split(r"[-–]", part)
                        if len(ab) == 2 and ab[0].strip().isdigit() and ab[1].strip().isdigit():
                            a, b = int(ab[0]), int(ab[1])
                            if 1 <= a <= b <= 350 and b - a <= 20:
                                ids.extend(range(a, b + 1))
                            else:
                                ok_b = False
                        else:
                            ok_b = False
                    elif part.isdigit() and 1 <= int(part) <= 350:
                        ids.append(int(part))
                    else:
                        ok_b = False
                if ok_b and ids:
                    for k_id in ids:
                        if p.zone == "appendix" and paper.n_references >= 5:
                            is_oor = k_id not in appendix_numbers
                        else:
                            is_oor = (paper.n_references >= 5 and k_id > _max_ref) or (bool(_valid_ref_nums) and k_id not in _valid_ref_nums)
                        if is_oor and _is_rnd:
                            continue
                        citation_totals[scope] += 1
                        if is_oor:
                            absent_entries[scope].append(f"{prefix(p)}p.{p.page_start} [{k_id}]")
                        elif scope == ("main_core", False):
                            _num_ev.append((f"N:{k_id}", psec))
        if scope != ("main_core", False):
            continue
        for m in _ay_item_re.finditer(ptxt):
            fw = m.group(1).strip().split()[0].lower()
            if fw in _ay_stop or len(fw) < 3:
                continue
            _ay_ev.append((f"AY:{fw}_{m.group(2)[:4]}", psec))

    # For superscript natbib (`numbers,super`), PDF text merges superscript digits into words (`results2,1`);
    # verify via compiled .aux + non-nocite TeX main body citation calls so valid supernum papers are never false-blocked!
    _aux_ok = bool(
        tex_proj and tex_proj.tex_main_cite_groups >= 3
        and (
            (tex_proj.aux_path is not None and tex_proj.aux_citation_groups >= 3 and len(tex_proj.aux_cited_keys) >= 1)
            or (tex_proj.aux_path is None and len(tex_proj.tex_main_cite_events) >= 3)
        )
    )
    if natbib_num_style == "super" and _aux_ok and total_cite_inst < tex_proj.tex_main_cite_inst:
        total_cite_groups = tex_proj.tex_main_cite_groups
        total_cite_inst = tex_proj.tex_main_cite_inst
        _cite_ev = list(tex_proj.tex_main_cite_events)
        intro_cite_inst = sum(1 for _, s in _cite_ev if re.search(r"\bintroduction\b|^1\.?\s", s or "", re.I))
        _cited_sec_norms = {re.sub(r"[^a-z0-9]+", " ", s.lower()).strip() for _, s in _cite_ev if s}
        if _cited_sec_norms and non_concl_secs:
            zero_cite_secs = sum(
                1 for k, _ in non_concl_secs
                if not any(
                    re.sub(r"^\d+\.?\s*", "", re.sub(r"[^a-z0-9]+", " ", top_sec_titles.get(k, k).lower())).strip() in cs
                    or cs in re.sub(r"[^a-z0-9]+", " ", top_sec_titles.get(k, k).lower()).strip()
                    for cs in _cited_sec_norms
                )
            )
    elif paper.citation_style == "numbered" and len(_num_ev) >= 1:
        _cite_ev = _num_ev
    elif paper.citation_style == "author_year" and len(_ay_ev) >= 1:
        _cite_ev = _ay_ev
    elif len(_num_ev) >= len(_ay_ev) * 1.2 and len(_num_ev) >= 1:
        _cite_ev = _num_ev
    else:
        _cite_ev = _ay_ev if len(_ay_ev) >= len(_num_ev) else _num_ev

    cite_recite3_pct = np.nan
    cite_gini = np.nan
    cite_top_sec_share_pct = np.nan
    cite_unique_ratio_pct = np.nan
    rw_cite_share_pct = np.nan
    rw_word_share_pct = np.nan
    _unique_cited_n = 0
    if len(_cite_ev) >= 1:
        _cc = collections.Counter(k for k, _ in _cite_ev)
        _unique_cited_n = len(_cc)
        if paper.n_references >= 5:
            cite_unique_ratio_pct = round(min(100.0, 100.0 * _unique_cited_n / paper.n_references), 2)
        if _unique_cited_n >= 5:
            _vals = sorted(_cc.values())
            _arr = np.array(_vals, dtype=float)
            _n = len(_arr)
            cite_gini = round(float((2.0 * np.sum(np.arange(1, _n + 1) * _arr) / (_n * np.sum(_arr))) - (_n + 1) / _n), 4)
            cite_recite3_pct = round(100.0 * sum(1 for v in _vals if v >= 3) / _n, 2)
            _sec_c = collections.Counter((s.split(".")[0].strip() if s else "0") for _, s in _cite_ev)
            cite_top_sec_share_pct = round(100.0 * _sec_c.most_common(1)[0][1] / len(_cite_ev), 2)

    _rw_paras = [p for p in main_paras if _rw_head_re.search(p.section or "")]
    if _rw_paras:
        _rw_w = len(re.findall(r"[A-Za-z0-9]+", " ".join(p.text for p in _rw_paras)))
        rw_word_share_pct = round(100.0 * _rw_w / n_main_words, 2)
        if len(_cite_ev) >= 8:
            _rw_ev = [e for e in _cite_ev if _rw_head_re.search(e[1] or "")]
            rw_cite_share_pct = round(100.0 * len(_rw_ev) / len(_cite_ev), 2)

    # Length-invariant Kolmogorov complexity proxy (sliding 2KB zlib-9 + fixed 16KB lowercase prefix)
    _raw_b = "\n\n".join(p.text for p in main_paras).encode("utf-8")
    if len(_raw_b) >= 2000:
        _z2k = [len(zlib.compress(_raw_b[i : i + 2000], 9)) / 2000.0 for i in range(0, len(_raw_b) - 1999, 1000)]
        prose_zlib_2k = round(float(np.mean(_z2k)), 4)
    elif len(_raw_b) >= 400:
        prose_zlib_2k = round(len(zlib.compress(_raw_b, 9)) / len(_raw_b), 4)
    else:
        prose_zlib_2k = np.nan
    _clean_b = " ".join(re.findall(r"[a-z]+", main_text.lower())).encode("ascii", "ignore")
    prose_zlib_clean_16k = (
        round(len(zlib.compress(_clean_b[:16000], 9)) / 16000.0, 4) if len(_clean_b) >= 16000 else np.nan
    )

    # --- Group G: Macro Section & Visual Budget (NO appendix-size penalty!) ---
    intro_w = 0
    method_w = 0
    eval_w = 0
    for k, text_k in top_secs.items():
        title_k = top_sec_titles.get(k, k)
        wk = len(text_k.split())
        if re.search(r"\bintroduction\b|^1\.?\s", title_k, re.I):
            intro_w += wk
        elif re.search(r"related\s+work|prior\s+work|conclusion|summary|discussion|limitation|ethic", title_k, re.I):
            continue
        elif re.search(r"experiment|evaluation|result|empirical|ablation|analysis|case\s+stud|finding", title_k, re.I):
            eval_w += wk
        else:
            method_w += wk

    # --- Group E: Rhythm, Syntax, Voice, Local Coherence & Lexical Naturalness ---
    colons = len(re.findall(r"(?<!\d):(?:\s+[A-Za-z])", main_no_cites))
    semicolons = len(re.findall(r";", main_no_cites))
    emdashes = len(re.findall(r"(?:—|\s--\s|\s---\s|(?<=[a-z])—(?=[a-z]))", main_no_cites))
    list_paras = sum(1 for p in main_paras if p.is_list_item)
    leadin_paras = sum(1 for p in main_paras if p.has_leadin_bold)
    participle_hits = [m.group(0).strip() for m in PARTICIPLE_TAIL_RE.finditer(main_no_cites)]
    contrastive_hits = [m.group(0).strip() for m in CONTRASTIVE_FRAME_RE.finditer(main_no_cites)]
    we_hits = len(FIRST_PERSON_WE_RE.findall(main_no_cites))
    triadic_hits = [m.group(0).strip() for m in TRIADIC_LIST_RE.finditer(main_no_cites)]

    # Natural language breathing room, within-paper anti-padding, causal argumentation, scoreboard shorthand, stat clutter & cross-section echo
    alpha_words = re.findall(r"\b[A-Za-z]+\b", main_no_cites)
    n_alpha = max(1, len(alpha_words))
    func_word_alpha_pct = round(sum(1 for w in alpha_words if w.lower() in FUNC_WORDS) / n_alpha * 100.0, 2)
    aux_modal_alpha_pct = round(sum(1 for w in alpha_words if w.lower() in AUX_BE_MODAL) / n_alpha * 100.0, 2)
    mean_alpha_word_len = round(float(np.mean([len(w) for w in alpha_words])), 3) if alpha_words else 0.0

    # Within-paper paragraph & section distributions (data-backed anti-padding guards!)
    para_func_vals = []
    for p in main_paras:
        pnc, _, _ = strip_citations_for_num_count(p.text, paper.citation_style, max_ref_num=paper.n_references)
        paw = re.findall(r"\b[A-Za-z]+\b", pnc)
        if len(paw) >= 20:
            para_func_vals.append(sum(1 for w in paw if w.lower() in FUNC_WORDS) / len(paw) * 100.0)
    para_func_word_p10 = round(float(np.percentile(para_func_vals, 10)), 2) if len(para_func_vals) >= 4 else np.nan
    para_func_word_iqr = round(float(np.percentile(para_func_vals, 75) - np.percentile(para_func_vals, 25)), 2) if len(para_func_vals) >= 4 else np.nan
    sec_func_vals = []
    sec_num_vals = []
    measured_sections = []
    for sk, stxt in top_secs.items():
        if len(stxt.split()) < 150:
            continue
        snc, _, _ = strip_citations_for_num_count(stxt, paper.citation_style, max_ref_num=paper.n_references)
        saw = re.findall(r"\b[A-Za-z]+\b", snc)
        if len(saw) >= 100:
            measured_sections.append(top_sec_titles[sk])
            sec_func_vals.append(sum(1 for w in saw if w.lower() in FUNC_WORDS) / len(saw) * 100.0)
            sec_num_vals.append(len(count_data_numbers(stxt, paper.citation_style, max_ref_num=paper.n_references)) / max(1, len(snc.split())) * 100.0)
    sec_func_word_min = round(min(sec_func_vals), 2) if sec_func_vals else np.nan
    sec_num_density_max = round(max(sec_num_vals), 2) if sec_num_vals else np.nan
    spelled_num_hits = SPELLED_NUM_RE.findall(main_no_cites)
    spelled_num_per_1000w = round(len(spelled_num_hits) / n_main_words * 1000.0, 2)
    stat_clutter_hits = STAT_CLUTTER_RE.findall(main_no_cites)
    stat_clutter_per_1000w = round(len(stat_clutter_hits) / n_main_words * 1000.0, 2)
    top_heads = [s["title"] for s in paper.sections if s["zone"] == "main_core" and re.match(r"^(?:\d+|[IVX]+)\.?\s+", s["title"])]
    sec_head_words_mean = round(float(np.mean([len(re.sub(r"^(?:\d+|[IVX]+)\.?\s+", "", h).split()) for h in top_heads])), 2) if top_heads else np.nan

    # Content-word bigrams for LOO implicit novel compound concept detection ("staged attack", "static realism")
    content_bigram_counts: collections.Counter[str] = collections.Counter()
    # Core-noun pre-modifier counts for Layer 2 advisory term-consistency table (e.g., linked/shared/curated wiki)
    core_noun_mod_counts: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    core_noun_tf: collections.Counter[str] = collections.Counter()
    for seg in re.split(r"[.!?;\n]+", main_no_cites.lower()):
        btoks = re.findall(r"\b[a-z][a-z\-]{2,18}\b", seg)
        for a, b in zip(btoks, btoks[1:]):
            if a not in _BIGRAM_STOP and b not in _BIGRAM_STOP:
                content_bigram_counts[f"{a} {b}"] += 1
        for cl in re.split(r"[,;:()\[\]\"?!]+", seg):
            ctoks = re.findall(r"[a-z][a-z\-]{1,}", cl)
            for idx_c, tk in enumerate(ctoks):
                h = _singular_noun(tk)
                if h not in _CORE_MOD_NON_MOD and len(h) >= 3 and not h.endswith("ly"):
                    core_noun_tf[h] += 1
                    if idx_c > 0:
                        m_tok = ctoks[idx_c - 1]
                        if m_tok not in _CORE_MOD_NON_MOD and len(m_tok) >= 3 and not m_tok.endswith("ly"):
                            core_noun_mod_counts[h][m_tok] += 1

    # Closed-class discourse signals + pure statistical LM sentence tokens & echo_delta_pct
    without_samples: list[dict[str, Any]] = []
    because_open_samples: list[dict[str, Any]] = []
    lm_sent_records: list[dict[str, Any]] = []
    n_latin_abbr_sents = 0
    main_sents_nc = [strip_citations_for_num_count(st, paper.citation_style, max_ref_num=paper.n_references)[0] for _, _, st, _, _, _, _ in sent_meta]
    for (sec, pg, st, _, _, _, _), snc in zip(sent_meta, main_sents_nc):
        if WITHOUT_CLAUSE_RE.search(snc):
            without_samples.append({"page": pg, "section": sec, "quote": st[:170]})
        if BECAUSE_OPENER_RE.search(snc):
            because_open_samples.append({"page": pg, "section": sec, "quote": st[:170]})
        if LATIN_ABBR_RE.search(st):
            n_latin_abbr_sents += 1
        lm_toks = tokenize_lm_sentence(snc)
        if lm_toks:
            lm_sent_records.append({"page": pg, "section": sec, "quote": st[:180], "tokens": lm_toks})
    _n_ms = max(1, len(sent_meta))
    without_sent_pct = round(len(without_samples) / _n_ms * 100.0, 2)
    because_open_pct = round(len(because_open_samples) / _n_ms * 100.0, 2)
    latin_abbr_sent_pct = round(n_latin_abbr_sents / _n_ms * 100.0, 2)
    spelled_frac_hits = SPELLED_FRAC_RE.findall(main_no_cites)
    spelled_frac_per_1000w = round(len(spelled_frac_hits) / n_main_words * 1000.0, 2)
    echo_delta_pct = compute_echo_delta_pct([r["tokens"] for r in lm_sent_records])

    # Codex R1 mined syntactic cadence, anaphora continuity & preposition-naturalness features
    n_main_sents = max(1, len(sent_meta))
    comma_pivot_samples = []
    for (sec, pg, st, _, _, _, _), snc in zip(sent_meta, main_sents_nc):
        if COMMA_PIVOT_RE.search(re.sub(r"\([^()]*\)", "", snc)):
            comma_pivot_samples.append({"page": pg, "section": sec, "quote": st[:170]})
    comma_pivot_pct = round(len(comma_pivot_samples) / n_main_sents * 100.0, 2)
    low_toks = re.findall(r"\b[a-z]+\b", main_no_cites.lower())
    n_all_preps = sum(1 for w in low_toks if w in ALL_PREPS)
    n_spat_preps = sum(1 for w in low_toks if w in SPATIAL_PREPS)
    spatial_prep_pct = round(n_spat_preps / max(1, n_all_preps) * 100.0, 2)
    pronoun_opener_pct = round(sum(1 for snc in main_sents_nc if PRONOUN_OPENER_RE.search(snc.strip())) / n_main_sents * 100.0, 2)
    gerund_opener_pct = round(sum(1 for snc in main_sents_nc if GERUND_OPENER_RE.search(snc.strip())) / n_main_sents * 100.0, 2)
    passive_be_per_1000w = round(len(PASSIVE_BE_RE.findall(main_no_cites)) / n_main_words * 1000.0, 2)
    copula_sent_pct = round(sum(1 for snc in main_sents_nc if COPULA_PRED_RE.search(snc)) / n_main_sents * 100.0, 2)
    infinitive_to_per_1000w = round(len(INFINITIVE_TO_RE.findall(main_no_cites)) / n_main_words * 1000.0, 2)
    end_appendix_pct = round(sum(1 for _, _, st, _, _, _, _ in sent_meta if END_APPENDIX_RE.search(st)) / n_main_sents * 100.0, 2)
    para_sent_lens = [len(split_sentences(p.text)) for p in main_paras if len(p.text.split()) >= 20]
    para_3to4_sent_pct = round(sum(1 for k in para_sent_lens if k in (3, 4)) / max(1, len(para_sent_lens)) * 100.0, 2) if para_sent_lens else np.nan
    bare_open_cnt = 0
    for snc in main_sents_nc:
        ws = re.findall(r"[A-Za-z][A-Za-z\-]*", snc)
        if len(ws) >= 4 and ws[0].lower() not in _DET_OR_FUNC_OPENERS and ws[0][0].isupper() and ws[1][0].islower():
            bare_open_cnt += 1

    # Codex R2 Feature-Mining discoveries (all pure-Python, max|rho|<=0.50 across 151 cols, P100/P0 on both drafts!)
    _COORD_CONJ = {"and", "or", "but", "nor", "yet"}
    _DET_31 = {
        "a", "an", "the", "this", "that", "these", "those",
        "my", "your", "his", "her", "its", "our", "their",
        "each", "every", "some", "any", "no", "all", "both",
        "either", "neither", "many", "much", "few", "several",
        "most", "another", "such", "which", "whose",
    }
    _PREP_41 = ALL_PREPS | {
        "above", "below", "near", "upon", "toward", "towards", "onto", "off",
        "per", "via", "despite", "unlike", "until", "since", "beside", "besides",
        "except", "beyond", "underneath", "amid", "concerning",
    }
    _r2_qual_sents: list[list[str]] = []
    for snc in main_sents_nc:
        toks_all = re.findall(r"[A-Za-z]+", snc.lower())
        if sum(1 for w in toks_all if len(w) >= 2) >= 6:
            _r2_qual_sents.append(toks_all)
    if _r2_qual_sents:
        _r2_toks = [w for s in _r2_qual_sents for w in s]
        _n_a = sum(1 for w in _r2_toks if w in ("a", "an"))
        _n_the = sum(1 for w in _r2_toks if w == "the")
        indef_article_share_pct = round(100.0 * _n_a / max(1, _n_a + _n_the), 2) if (_n_a + _n_the) >= 5 else np.nan
        coord_sent_pct = round(100.0 * sum(1 for s in _r2_qual_sents if any(w in _COORD_CONJ for w in s)) / len(_r2_qual_sents), 2)
        nodet_sent_pct = round(100.0 * sum(1 for s in _r2_qual_sents if not any(w in _DET_31 for w in s)) / len(_r2_qual_sents), 2)
        _n_p41 = sum(1 for w in _r2_toks if w in _PREP_41)
        of_prep_share_pct = round(100.0 * sum(1 for w in _r2_toks if w == "of") / max(1, _n_p41), 2) if _n_p41 >= 10 else np.nan
        # Adjacent-sentence function-word bigram Jaccard x 100
        _fw_sets = []
        for s in _r2_qual_sents:
            fws = [w for w in s if w in FUNC_WORDS]
            _fw_sets.append(set(zip(fws, fws[1:])))
        _jacs = []
        for s1, s2 in zip(_fw_sets, _fw_sets[1:]):
            u = len(s1 | s2)
            if u > 0:
                _jacs.append(len(s1 & s2) / u * 100.0)
        fw_bigram_sim_pct = round(float(np.mean(_jacs)), 3) if _jacs else np.nan
        # Codex R3 Feature-Mining final structural diagnostics (observational/info, 0/118 & 0/91 across sliding windows!)
        article_opener_pct = round(100.0 * sum(1 for s in _r2_qual_sents if s[0] in ("the", "a", "an")) / len(_r2_qual_sents), 2)
        _vague_q = {"some", "several", "many", "few", "much", "numerous", "various"}
        vague_quant_per_1000w = round(1000.0 * sum(1 for w in _r2_toks if w in _vague_q) / max(1, len(_r2_toks)), 2)
    else:
        indef_article_share_pct = np.nan
        coord_sent_pct = np.nan
        nodet_sent_pct = np.nan
        of_prep_share_pct = np.nan
        fw_bigram_sim_pct = np.nan
        article_opener_pct = np.nan
        vague_quant_per_1000w = np.nan

    # Codex R3: % of >=3-sentence paragraphs whose first sentence is strictly shortest (punchline-first AI template)
    _ge3_paras = 0
    _first_short_paras = 0
    for p in main_paras:
        ps = split_sentences(p.text)
        qlens = []
        for s in ps:
            snc_p, _, _ = strip_citations_for_num_count(s, paper.citation_style, max_ref_num=_mref, ref_numbers=paper.ref_numbers)
            toks_p = re.findall(r"[A-Za-z]+", snc_p)
            if sum(1 for w in toks_p if len(w) >= 2) >= 6:
                qlens.append(len(toks_p))
        if len(qlens) >= 3:
            _ge3_paras += 1
            if qlens[0] < min(qlens[1:]):
                _first_short_paras += 1
    para_first_shortest_pct = round(100.0 * _first_short_paras / _ge3_paras, 2) if _ge3_paras >= 3 else np.nan

    # 8-gram repetition share across main prose (closes swapped-noun template loops! Pre-ChatGPT median=0.28%, max=3.36%)
    _alpha_low_stream = re.findall(r"[a-z]+", main_no_cites.lower())
    if len(_alpha_low_stream) >= 40:
        _g8 = [tuple(_alpha_low_stream[i : i + 8]) for i in range(len(_alpha_low_stream) - 7)]
        ngram8_dup_pct = round(100.0 * (1.0 - len(set(_g8)) / len(_g8)), 2)
    else:
        ngram8_dup_pct = 0.0

    # Anti-gaming integrity guards (empirically 0/119 FP on pre-2022 corpus!):
    # 1. Duplicate / near-duplicate paragraph padding (pre-2022 max = 1.08%)
    _norm_para_toks: list[list[str]] = []
    for p in main_paras:
        pt = re.findall(r"[a-z0-9]+", p.text.lower())
        if len(pt) >= 15:
            _norm_para_toks.append(pt)
    _dup_paras = 0
    _seen_exact: set[str] = set()
    _seen_4g: list[set[tuple[str, ...]]] = []
    for pt in _norm_para_toks:
        key_ex = " ".join(pt)
        g4 = set(zip(pt, pt[1:], pt[2:], pt[3:])) if len(pt) >= 4 else set()
        is_dup = key_ex in _seen_exact
        if not is_dup and g4:
            for prev_g4 in _seen_4g:
                if prev_g4 and len(g4 & prev_g4) / max(1, len(g4 | prev_g4)) >= 0.85:
                    is_dup = True
                    break
        if is_dup:
            _dup_paras += 1
        else:
            _seen_exact.add(key_ex)
            if g4:
                _seen_4g.append(g4)
    dup_para_pct = round(100.0 * _dup_paras / max(1, len(_norm_para_toks)), 2) if _norm_para_toks else 0.0

    # Also check exact duplicate >=8-word sentences (closes shuffled-sentence padding; pre-2022 max = 2.10%)
    _long_sents = [re.sub(r"[^a-z0-9]+", " ", st.lower()).strip() for _, _, st, _, _, _, _ in sent_meta]
    _long_sents = [s for s in _long_sents if len(s.split()) >= 8]
    _seen_s: set[str] = set()
    _dup_sents = 0
    for s in _long_sents:
        if s in _seen_s:
            _dup_sents += 1
        else:
            _seen_s.add(s)
    dup_sent_pct = round(100.0 * _dup_sents / max(1, len(_long_sents)), 2) if _long_sents else 0.0

    _mattr_val = round(compute_mattr(main_words, 100), 4)
    degenerate_prose_flags: list[dict[str, Any]] = []
    # Proofs often restate theorems verbatim. Keep the original strict
    # main-text check independent of cross-section review suggestions.
    prose = [p for p in paper.paragraphs if spot_prose(p)
             and len(re.findall(r"\b[A-Za-z]+\b", p.text)) >= 15
             and not re.search(r"[=≤≥∑∫∈→]|^(?:Lemma|Theorem|Corollary|Proposition)\s+\d", p.text)]
    outside = {p.text for p in prose if p.zone != "main_core"}
    repeated_text = collections.Counter(p.text for p in prose if p.text in outside)
    copies = [p for p in prose if repeated_text[p.text] > 1]
    if copies:
        degenerate_prose_flags.append({
            "rule": "IN.duplicate_prose", "severity": "WARN",
            "message": "Review repeated prose outside the main body.",
            "location": " · ".join(f"{prefix(p)}p.{p.page_start} {p.text[:100]}" for p in copies),
        })
    exact_paras = collections.Counter(p.text for p in main_paras if len(p.text.split()) >= 15)
    repeated = [p for p in main_paras if exact_paras[p.text] > 1]
    if repeated:
        degenerate_prose_flags.append({
            "rule": "IN.duplicate_prose", "severity": "FAIL", "confirmed": True,
            "message": "Repeated main-body paragraph.",
            "location": " · ".join(f"{prefix(p)}p.{p.page_start} {p.text[:100]}" for p in repeated),
        })
    elif _dup_paras >= 2 and dup_para_pct >= 8.0:
        degenerate_prose_flags.append({
            "rule": "IN.duplicate_prose",
            "severity": "FAIL",
            "message": f"{_dup_paras}/{len(_norm_para_toks)} ({dup_para_pct:.1f}%) main-body paragraphs are exact or near-duplicates.",
        })
    elif _dup_sents >= 6 and dup_sent_pct >= 10.0:
        degenerate_prose_flags.append({
            "rule": "IN.duplicate_prose",
            "severity": "FAIL",
            "confirmed": sum(n - 1 for n in collections.Counter(st for _, _, st, *_ in sent_meta if len(st.split()) >= 8).values()) >= 6,
            "message": f"{_dup_sents}/{len(_long_sents)} ({dup_sent_pct:.1f}%) main-body sentences (>=8w) are exact duplicates.",
        })
    elif ngram8_dup_pct >= 12.0:
        degenerate_prose_flags.append({
            "rule": "IN.duplicate_prose",
            "severity": "FAIL",
            "message": f"Repeated 8-word template spans account for {ngram8_dup_pct:.1f}% of main prose.",
        })
    elif ngram8_dup_pct >= 6.0:
        degenerate_prose_flags.append({
            "rule": "W.repetitive_templates",
            "severity": "WARN",
            "message": f"High 8-word phrase repetition ({ngram8_dup_pct:.1f}% of main prose).",
        })
    if n_main_words >= 800 and (total_cite_inst == 0 or (paper.n_references >= 15 and total_cite_inst <= 2)):
        degenerate_prose_flags.append({
            "rule": "IN.uncited_body",
            "severity": "FAIL",
            "message": f"Main body has {n_main_words} words with only {total_cite_inst} detected in-text citation(s) despite {paper.n_references} references.",
        })
    if (
        (not math.isnan(prose_zlib_2k) and prose_zlib_2k < 0.41)
        or (_mattr_val > 0 and _mattr_val < 0.54 and n_main_words >= 800)
        or (not math.isnan(prose_zlib_2k) and prose_zlib_2k < 0.46 and _mattr_val < 0.60 and func_word_alpha_pct > 45.0)
    ):
        degenerate_prose_flags.append({
            "rule": "IN.boilerplate_padding",
            "severity": "FAIL",
            "message": (
                f"Degenerate low-entropy boilerplate prose detected (zlib_2k={prose_zlib_2k:.3f}, MATTR-100={_mattr_val:.3f}, "
                f"func_words={func_word_alpha_pct:.1f}%)."
            ),
        })
    elif not math.isnan(prose_zlib_2k) and prose_zlib_2k < 0.47 and _mattr_val < 0.62 and func_word_alpha_pct > 41.0:
        degenerate_prose_flags.append({
            "rule": "W.low_complexity_prose",
            "severity": "WARN",
            "message": f"Unusually repetitive/smoothed prose (zlib_2k={prose_zlib_2k:.3f}, MATTR-100={_mattr_val:.3f}, func_words={func_word_alpha_pct:.1f}%).",
        })
    if paper.citation_style == "numbered" and paper.n_references >= 5:
        for scope, entries in absent_entries.items():
            missing, total = len(entries), citation_totals[scope]
            invalid = (missing >= 5 and missing / total >= 0.25) or (missing >= 3 and missing == total)
            if missing < 2:
                continue
            zone, caption = scope
            source = ZONES[zone] + (" captions" if caption else " prose")
            bibliography = f"the parsed bibliography ({paper.n_references} unique entries)"
            if zone == "appendix" and paper.supplementary_ref_numbers:
                bibliography = "the main or supplementary bibliography"
            degenerate_prose_flags.append({
                "rule": "IN.invalid_cites" if invalid else "C.out_of_range",
                "severity": "FAIL" if invalid else "WARN",
                "confirmed": invalid and bool(_valid_ref_nums),
                "location": ", ".join(entries),
                "message": f"{source}: {missing}/{total} numbered citations do not exist in {bibliography}.",
            })
    if paper.n_references >= 15 and len(_cite_ev) >= 10 and _unique_cited_n <= 3:
        degenerate_prose_flags.append({
            "rule": "IN.invalid_cites",
            "severity": "FAIL",
            "message": f"Only {_unique_cited_n} unique reference(s) cited across {len(_cite_ev)} main-body mentions despite {paper.n_references} bibliography entries.",
        })
    bare_opener_pct = round(bare_open_cnt / n_main_sents * 100.0, 2)

    causal_per_1000w = round(len(CAUSAL_RE.findall(main_no_cites)) / n_main_words * 1000.0, 2)
    signpost_per_1000w = round(len(SIGNPOST_RE.findall(main_no_cites)) / n_main_words * 1000.0, 2)
    scoreboard_per_1000w = round(len(SCOREBOARD_RE.findall(main_no_cites)) / n_main_words * 1000.0, 2)
    decimal_num_pct = round(sum(1 for n in body_nums if "." in n) / max(1, len(body_nums)) * 100.0, 2) if body_nums else 0.0
    commas_per_sent = round(sum(st.count(",") for _, _, st, _, _, _, _ in sent_meta) / max(1, len(sent_meta)), 2)
    ge4_comma_sent_pct = round(sum(1 for _, _, st, _, _, _, _ in sent_meta if st.count(",") >= 4) / max(1, len(sent_meta)) * 100.0, 2)
    para_open_2num_cnt = 0
    para_open_dump_samples = []
    for p in main_paras:
        ps = split_sentences(p.text)
        if ps:
            n0 = len(count_data_numbers(ps[0], paper.citation_style, max_ref_num=paper.n_references))
            if n0 >= 2:
                para_open_2num_cnt += 1
            if n0 >= 3:
                para_open_dump_samples.append({"section": p.section, "page": p.page_start, "n_nums": n0, "quote": ps[0][:170]})
    para_open_2num_pct = round(para_open_2num_cnt / max(1, len(main_paras)) * 100.0, 2)

    # Abstract vs Conclusion / final main section exact-number overlap (closes renaming Conclusion -> Discussion)
    abs_nontriv = set(_normalize_nontrivial_nums(abs_nums))
    concl_paras = [p for p in main_paras if re.search(r"conclu|summary|discussion", p.section, re.I)]
    if not concl_paras and main_paras:
        last_sec_name = main_paras[-1].section
        concl_paras = [p for p in main_paras if p.section == last_sec_name]
    concl_txt = " ".join(p.text for p in concl_paras)
    concl_nontriv = set(_normalize_nontrivial_nums(count_data_numbers(concl_txt, paper.citation_style, max_ref_num=paper.n_references)))
    abs_concl_shared = sorted(abs_nontriv & concl_nontriv)

    # Retain the actual lines, since the closing paragraph can span pages.
    shared_lines = {}
    if abs_concl_shared:
        shared = set(abs_concl_shared[:15])
        for part, paras in (("abstract", [p for p in paper.paragraphs if p.zone == "abstract"]),
                            ("closing", concl_paras)):
            hits = []
            for para in paras:
                for page, line in zip(para.line_pages, para.line_texts):
                    tokens = re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", line)
                    if shared.intersection(_normalize_nontrivial_nums(tokens)):
                        hits.append(f"p.{page} {para.section} · {line}")
            shared_lines[part] = hits

    # --- Layer 2: Localized Actionable Hotspots (Abstract + Main Body Sentences / Paragraphs / Captions / Tables) ---
    all_target_sents = list(sent_meta)
    if abs_text:
        for abs_s in split_sentences(abs_text):
            an = len(count_data_numbers(abs_s, paper.citation_style, max_ref_num=paper.n_references))
            aw = len(re.findall(r"[A-Za-z0-9]+", abs_s))
            acon = count_sentence_concepts(abs_s, paper.citation_style)
            adh = [m.group(0) for m in DEFENSIVE_HEDGE_RE.finditer(abs_s)]
            all_target_sents.append(("Abstract", 1, abs_s, an, aw, acon, adh))

    sentence_hotspots = []
    table_echo_sentences = []
    for sec, pg, st, nn, sw, con, dh in all_target_sents:
        st_nc, _, _ = strip_citations_for_num_count(st, paper.citation_style, max_ref_num=paper.n_references)
        tags = []
        severity_score = 0
        if len(con) >= 4:
            tags.append(f"concepts({len(con)})")
            severity_score += 3 + (len(con) - 4)
        if nn >= 4:
            tags.append(f"numbers({nn})")
            severity_score += 3 + min(6, nn - 4)
        sb_hits = len(SCOREBOARD_RE.findall(st_nc))
        if sb_hits >= 2:
            tags.append(f"scoreboard({sb_hits})")
            severity_score += 2 + min(4, sb_hits - 2)
        sc_hits = STAT_CLUTTER_RE.findall(st_nc)
        if len(sc_hits) >= 2:
            tags.append(f"stat_clutter({','.join(sc_hits[:3])})")
            severity_score += 3
        if table_num_set:
            st_echo = sorted(set(_normalize_nontrivial_nums(count_data_numbers(st, paper.citation_style, max_ref_num=paper.n_references))) & table_num_set)
            if len(st_echo) >= 3:
                tags.append(f"table_echo({len(st_echo)})")
                severity_score += 3
                table_echo_sentences.append({"page": pg, "section": sec, "nums": st_echo[:6], "quote": st[:170]})
        if dh:
            tags.append(f"defensive({dh[0][:24]})")
            severity_score += 4
        st_alpha = re.findall(r"\b[A-Za-z]+\b", st_nc)
        st_func_pct = sum(1 for w in st_alpha if w.lower() in FUNC_WORDS) / max(1, len(st_alpha)) * 100.0
        if sw >= 20 and st_func_pct < 22.0 and (st.count(",") >= 4 or len(re.findall(r"\([^()]{6,}\)", st_nc)) >= 2):
            tags.append(f"telegraph(func={st_func_pct:.0f}%)")
            severity_score += 3
        has_tail = (TAIL_PAREN_RE.search(st_nc) and not _PURE_REF_PAREN_RE.search(st_nc)) or TAIL_CAVEAT_RE.search(st_nc) or TAIL_PARTICIPLE_RE.search(st_nc)
        if has_tail and sw >= 28:
            tags.append("tail_tackon")
            severity_score += 2
        if sw > 42:
            tags.append(f"long({sw}w)")
            severity_score += 2
        # Threshold >=3 ensures any single severe defect (e.g. >=4 numbers, >=4 concepts, >=3 table echoes, stat clutter) surfaces!
        if tags and severity_score >= 3:
            sentence_hotspots.append({
                "page": pg, "section": sec, "score": severity_score,
                "tags": tags, "quote": st[:190],
            })
    sentence_hotspots.sort(key=lambda d: (-d["score"], d["page"]))
    n_sentence_hotspots_total = len(sentence_hotspots)
    hotspot_sent_pct = round(n_sentence_hotspots_total / max(1, len(all_target_sents)) * 100.0, 2)

    caption_hotspots = []
    for c in main_caps:
        cw = len(re.findall(r"[A-Za-z0-9]+", c.text))
        cn = len(count_data_numbers(c.text, paper.citation_style))
        cd, ce = metric_dimension_profile(c.text)
        ctags = []
        if cw > 75:
            ctags.append(f"{cw}w")
        if cn >= 5:
            ctags.append(f"{cn}_nums")
        if cd >= 2 and ce > 0.4:
            ctags.append(f"{cd}_dims(H={ce})")
        if ctags:
            caption_hotspots.append({
                "page": c.page, "target": f"{c.kind.title()} {c.num}",
                "tags": ctags, "quote": c.text[:170],
            })

    table_hotspots = []
    for t in main_tables:
        ttags = []
        td, te = metric_dimension_profile(t.header_text + " " + t.cell_text)
        if td >= 3:
            ttags.append(f"multi_dim({td}_dims)")
        h_dots = sorted({tok for c in t.header_cells for tok in find_truncated_dot_abbrs(c)})
        if len(h_dots) >= 2:
            ttags.append(f"header_dot_abbr({','.join(h_dots[:6])})")
        if t.n_fill_colors >= 2:
            ttags.append(f"fill_colors({t.n_fill_colors})")
        if t.med_font_size > 0 and t.med_font_size / max(1.0, paper.body_size) < 0.68:
            ttags.append(f"small_font({t.med_font_size:.1f}pt)")
        if t.row_spacing_ratio > 0 and t.row_spacing_ratio < 0.98:
            ttags.append(f"tight_rows({t.row_spacing_ratio:.2f}x)")
        if t.col_gap_p25_ratio > 0 and t.col_gap_p25_ratio < 1.15:
            ttags.append(f"tight_cols({t.col_gap_p25_ratio:.2f}x)")
        if ttags:
            table_hotspots.append({
                "page": t.page, "target": f"Table {t.caption_num}",
                "shape": f"{t.n_rows}r×{t.n_cols}c", "tags": ttags,
            })

    tail_tackon_sents = []
    for sec, pg, st, _, _, _, _ in sent_meta:
        st_nc, _, _ = strip_citations_for_num_count(st, paper.citation_style)
        tags = []
        if TAIL_PAREN_RE.search(st_nc) and not _PURE_REF_PAREN_RE.search(st_nc):
            tags.append("tail_paren")
        if TAIL_CAVEAT_RE.search(st_nc):
            tags.append("tail_caveat")
        if TAIL_PARTICIPLE_RE.search(st_nc):
            tags.append("tail_participle")
        if tags:
            tail_tackon_sents.append({"section": sec, "page": pg, "tags": tags, "quote": st[:180]})

    mod_stacks = find_modifier_stacks(main_no_cites)

    para_dim_counts = []
    para_dim_entropies = []
    high_entropy_paras = []
    for p in main_paras:
        nd, ent = metric_dimension_profile(p.text)
        para_dim_counts.append(nd)
        para_dim_entropies.append(ent)
        if nd >= 4:
            high_entropy_paras.append({"section": p.section, "page": p.page_start, "n_dims": nd, "entropy": ent, "quote": p.text[:160]})
    high_entropy_paras.sort(key=lambda d: (-d["n_dims"], -d["entropy"]))

    scores = {}
    para_coherence, para_jumpy_pct, jumpy_paras = compute_paragraph_coherence(main_paras, scores)
    paragraph_scores = []
    positions = collections.Counter()
    for p in main_paras:
        positions[p.section, p.page_start] += 1
        if id(p) in scores:
            paragraph_scores.append(dict(section=p.section, page=p.page_start,
                                         paragraph=positions[p.section, p.page_start], score=scores[id(p)]))

    lower_alpha_words = [
        w for w in re.findall(r"(?<![A-Za-z0-9_\-])[a-z]{4,18}(?![A-Za-z0-9_\-])", main_no_cites)
    ]

    sent_mean = float(np.mean(sent_word_counts)) if sent_word_counts else 0.0
    sent_std = float(np.std(sent_word_counts)) if sent_word_counts else 0.0
    para_mean = float(np.mean(para_word_counts)) if para_word_counts else 0.0
    para_std = float(np.std(para_word_counts)) if para_word_counts else 0.0

    metrics = {
        # Meta
        "main_words": n_main_words,
        "main_pages": paper.main_body_pages,
        "total_pages": paper.n_pages,
        "is_two_col": int(paper.is_two_col),

        # Group A: Number overload & burstiness
        "abstract_words": n_abs_words,
        "abstract_nums_per_100w": round(len(abs_nums) / max(1, n_abs_words) * 100, 2) if n_abs_words else np.nan,
        "body_nums_per_100w": round(len(body_nums) / n_main_words * 100, 2),
        "intro_nums_per_100w": round(len(intro_nums) / n_intro_words * 100, 2) if intro_paras else np.nan,
        "sent_num_p90": round(float(np.percentile(sent_num_counts, 90)), 2) if sent_num_counts else 0.0,
        "sent_num_max": int(max(sent_num_counts)) if sent_num_counts else 0,
        "sent_num_burst_rate": round(sum(1 for x in sent_num_counts if x >= 4) / max(1, len(sent_num_counts)) * 100, 2),
        "para_num_max": int(max(para_num_counts)) if para_num_counts else 0,
        "para_num_burst_rate": round(sum(1 for x in para_num_counts if x >= 10) / max(1, len(para_num_counts)) * 100, 2),

        # Group B: Concept load, coined/one-off terms, code primitives, synonym cycling, parens
        "sent_concepts_mean": round(float(np.mean(sent_concept_counts)), 2),
        "sent_concepts_p90": round(float(np.percentile(sent_concept_counts, 90)), 2),
        "sent_concept_overload_pct": round(sum(1 for x in sent_concept_counts if x >= 4) / max(1, len(sent_concept_counts)) * 100, 2),
        "coined_terms_per_1000w": round(len(coined_term_set) / n_main_words * 1000, 2),
        "oneoff_term_pct": round(len(oneoff_terms) / max(1, len(coined_term_set)) * 100, 1) if coined_term_set else 0.0,
        "mono_char_pct": round(mono_chars / n_main_chars * 100, 3),
        "mono_tokens_per_1000w": round(len(mono_tokens) / n_main_words * 1000, 2),
        "code_ident_per_1000w": round(len(code_idents) / n_main_words * 1000, 2),
        "inline_bold_pct": round(inline_bold_chars / n_main_chars * 100, 3),
        "inline_bold_phrases_per_1000w": round(len(inline_bold_phrases) / n_main_words * 1000, 2),
        "acronym_types_per_1000w": round(len(acronyms) / n_main_words * 1000, 2),
        "unexplained_acronym_rate": round(len(unexplained_acronyms) / max(1, len(acronyms)) * 100, 1) if acronyms else 0.0,
        "hyphen_compound_per_1000w": round(len(hyphens) / n_main_words * 1000, 2),
        "non_cite_parens_per_100w": round(len(substantive_parens) / n_main_words * 100, 2),
        "paren_char_share_pct": round(paren_chars / n_main_chars * 100, 2),

        # Group C: Main-body statistical audit notation clutter
        "stat_clutter_per_1000w": stat_clutter_per_1000w,

        # Group D: Figures, tables, prose-table echo & table heterogeneity
        "main_figures_count": len(main_fig_caps),
        "main_tables_count": len(main_tab_caps),
        "caption_words_mean": round(float(np.mean(cap_words)), 1) if cap_words else np.nan,
        "caption_words_max": int(max(cap_words)) if cap_words else np.nan,
        "cap_word_share_pct": cap_word_share_pct,
        "caption_nums_per_cap": round(float(np.mean(cap_nums)), 2) if cap_nums else np.nan,
        "caption_metric_dims_mean": round(float(np.mean(cap_dim_counts)), 2) if cap_dim_counts else np.nan,
        "caption_metric_entropy_mean": round(float(np.mean(cap_dim_entropies)), 3) if cap_dim_entropies else np.nan,
        "fig_subpanels_mean": round(float(np.mean(fig_subpanels)), 2) if fig_subpanels else np.nan,
        "table_cols_mean": round(float(np.mean([t.n_cols for t in main_tables])), 2) if main_tables else np.nan,
        "table_cols_max": int(max(t.n_cols for t in main_tables)) if main_tables else np.nan,
        "table_rows_mean": round(float(np.mean([t.n_rows for t in main_tables])), 2) if main_tables else np.nan,
        "table_rows_max": int(max(t.n_rows for t in main_tables)) if main_tables else np.nan,
        "table_cells_max": int(max(t.n_cells for t in main_tables)) if main_tables else np.nan,
        "table_numeric_cells_mean": round(float(np.mean([t.n_numeric_cells for t in main_tables])), 1) if main_tables else np.nan,
        "tab_cell_words_mean": tab_cell_words_mean,
        "tab_long_cell_pct": tab_long_cell_pct,
        "table_font_ratio": round(float(np.mean(tab_font_ratios)), 3) if tab_font_ratios else np.nan,
        "table_row_spacing_ratio": round(float(np.mean(tab_row_spacings)), 3) if tab_row_spacings else np.nan,
        "table_col_gap_p25_ratio": round(float(np.mean(tab_col_gaps)), 3) if tab_col_gaps else np.nan,
        "table_n_fill_colors": round(float(np.mean([t.n_fill_colors for t in main_tables])), 2) if main_tables else np.nan,
        "table_colored_text_pct": round(float(np.mean([t.colored_text_pct for t in main_tables])), 2) if main_tables else np.nan,
        "table_hdr_dot_abbr_pct": round(float(np.mean(tab_hdr_dot_pcts)), 2) if tab_hdr_dot_pcts else np.nan,
        "table_cell_dot_abbr_pct": round(float(np.mean(tab_cell_dot_pcts)), 2) if tab_cell_dot_pcts else np.nan,
        "table_row_paren_max_words": table_row_paren_max_words_val,
        "fig_words_mean": fig_words_mean,
        "fig_nums_mean": fig_nums_mean,
        "fig_dot_abbr_mean": fig_dot_abbr_mean,
        "table_num_echo_pct": table_num_echo_pct,
        "prose_table_echo_per_1000w": prose_table_echo_per_1000w,
        "table_metric_dims_mean": round(float(np.mean(tab_dim_counts)), 2) if tab_dim_counts else np.nan,
        "table_metric_entropy_mean": round(float(np.mean(tab_dim_ents)), 3) if tab_dim_ents else np.nan,

        # Group E: Citations & academic lineage
        "total_references": paper.n_references,
        "refs_per_main_page": round(paper.n_references / max(1, paper.main_body_pages), 2),
        "cites_per_1000w": round(total_cite_inst / n_main_words * 1000, 2),
        "cite_groups_per_1000w": round(total_cite_groups / n_main_words * 1000, 2),
        "intro_cites_per_1000w": round(intro_cite_inst / n_intro_words * 1000, 2) if intro_paras else np.nan,
        "zero_cite_section_frac": round(zero_cite_secs / max(1, len(non_concl_secs)) * 100, 1) if non_concl_secs else 0.0,
        "ref_median_age_yrs": ref_lineage["ref_median_age_yrs"],
        "ref_classic_5yr_pct": ref_lineage["ref_classic_5yr_pct"],
        "ref_arxiv_pct": ref_lineage["ref_arxiv_pct"],
        "ref_web_only_pct": ref_lineage["ref_web_only_pct"],
        "cite_laundry_list_pct": cite_laundry_pct,
        "cite_max_group_size": cite_max_grp,
        "narrative_cite_pct": narrative_cite_pct,
        "cite_recite3_pct": cite_recite3_pct,
        "cite_gini": cite_gini,
        "cite_top_sec_share_pct": cite_top_sec_share_pct,
        "cite_unique_ratio_pct": cite_unique_ratio_pct,
        "rw_cite_share_pct": rw_cite_share_pct,
        "rw_word_share_pct": rw_word_share_pct,

        # Group F: Rhythm, syntax, voice, local coherence & lexical naturalness
        "sent_len_mean": round(sent_mean, 2),
        "sent_len_std": round(sent_std, 2),
        "sent_len_cv": round(sent_std / max(1e-6, sent_mean), 3),
        "short_sent_frac": round(sum(1 for w in sent_word_counts if w < 10) / max(1, len(sent_word_counts)) * 100, 2),
        "long_sent_frac": round(sum(1 for w in sent_word_counts if w > 35) / max(1, len(sent_word_counts)) * 100, 2),
        "para_words_mean": round(para_mean, 1),
        "para_words_std": round(para_std, 1),
        "short_para_frac": round(sum(1 for w in para_word_counts if w < 40) / max(1, len(para_word_counts)) * 100, 2),
        "colon_per_1000w": round(colons / n_main_words * 1000, 2),
        "semicolon_per_1000w": round(semicolons / n_main_words * 1000, 2),
        "emdash_per_1000w": round(emdashes / n_main_words * 1000, 2),
        "list_para_frac": round(list_paras / max(1, len(main_paras)) * 100, 2),
        "leadin_para_frac": round(leadin_paras / max(1, len(main_paras)) * 100, 2),
        "participle_tail_per_1000w": round(len(participle_hits) / n_main_words * 1000, 2),
        "sent_tail_tackon_pct": round(len(tail_tackon_sents) / max(1, len(sent_meta)) * 100, 2),
        "modifier_stack_per_1000w": round(len(mod_stacks) / n_main_words * 1000, 2),
        "para_metric_dims_mean": round(float(np.mean(para_dim_counts)), 2) if para_dim_counts else 0.0,
        "para_multi_dim_pct": round(sum(1 for x in para_dim_counts if x >= 4) / max(1, len(para_dim_counts)) * 100, 2),
        "para_metric_entropy_mean": round(float(np.mean(para_dim_entropies)), 3) if para_dim_entropies else 0.0,
        "para_local_coherence": para_coherence,
        "para_jumpy_pct": para_jumpy_pct,
        "contrastive_frame_per_1000w": round(len(contrastive_hits) / n_main_words * 1000, 2),
        "first_person_we_per_1000w": round(we_hits / n_main_words * 1000, 2),
        "func_word_alpha_pct": func_word_alpha_pct,
        "para_func_word_p10": para_func_word_p10,
        "para_func_word_iqr": para_func_word_iqr,
        "sec_func_word_min": sec_func_word_min,
        "sec_num_density_max": sec_num_density_max,
        "spelled_num_per_1000w": spelled_num_per_1000w,
        "spelled_frac_per_1000w": spelled_frac_per_1000w,
        "without_sent_pct": without_sent_pct,
        "because_open_pct": because_open_pct,
        "latin_abbr_sent_pct": latin_abbr_sent_pct,
        "echo_delta_pct": echo_delta_pct,
        "aux_modal_alpha_pct": aux_modal_alpha_pct,
        "mean_alpha_word_len": mean_alpha_word_len,
        "causal_per_1000w": causal_per_1000w,
        "signpost_per_1000w": signpost_per_1000w,
        "scoreboard_per_1000w": scoreboard_per_1000w,
        "decimal_num_pct": decimal_num_pct,
        "commas_per_sent": commas_per_sent,
        "ge4_comma_sent_pct": ge4_comma_sent_pct,
        "para_open_2num_pct": para_open_2num_pct,
        "abs_concl_num_overlap": len(abs_concl_shared),
        "hotspot_sent_pct": hotspot_sent_pct,
        "sec_head_words_mean": sec_head_words_mean,
        "comma_pivot_pct": comma_pivot_pct,
        "spatial_prep_pct": spatial_prep_pct,
        "pronoun_opener_pct": pronoun_opener_pct,
        "bare_opener_pct": bare_opener_pct,
        "gerund_opener_pct": gerund_opener_pct,
        "copula_sent_pct": copula_sent_pct,
        "passive_be_per_1000w": passive_be_per_1000w,
        "infinitive_to_per_1000w": infinitive_to_per_1000w,
        "end_appendix_pct": end_appendix_pct,
        "para_3to4_sent_pct": para_3to4_sent_pct,
        "indef_article_share_pct": indef_article_share_pct,
        "coord_sent_pct": coord_sent_pct,
        "nodet_sent_pct": nodet_sent_pct,
        "of_prep_share_pct": of_prep_share_pct,
        "fw_bigram_sim_pct": fw_bigram_sim_pct,
        "article_opener_pct": article_opener_pct,
        "para_first_shortest_pct": para_first_shortest_pct,
        "vague_quant_per_1000w": vague_quant_per_1000w,
        "ngram8_dup_pct": ngram8_dup_pct,
        "dup_para_pct": dup_para_pct,
        "triadic_list_per_1000w": round(len(triadic_hits) / n_main_words * 1000, 2),
        "prose_zlib_2k": prose_zlib_2k,
        "prose_zlib_clean_16k": prose_zlib_clean_16k,
        "mattr_100": _mattr_val,

        # Group G: Macro section & visual allocation (NO appendix-size penalty)
        "intro_word_share_pct": round(intro_w / n_main_words * 100, 1) if intro_w > 0 else np.nan,
        "method_word_share_pct": round(method_w / n_main_words * 100, 1) if method_w > 0 else np.nan,
        "eval_word_share_pct": round(eval_w / n_main_words * 100, 1) if eval_w > 0 else np.nan,
        "visuals_per_main_page": round((len(main_fig_caps) + len(main_tab_caps)) / max(1, paper.main_body_pages), 2),
        "display_eq_per_main_page": round(paper.display_eq_count / max(1, paper.main_body_pages), 2),
    }

    evidence = {
        "paragraph_scores": paragraph_scores,
        "natbib_num_style": natbib_num_style,
        "top_number_burst_sentences": sent_bursts[:10],
        "top_number_burst_paragraphs": para_bursts[:8],
        "top_concept_overload_sentences": concept_overloads[:10],
        "defensive_prose_samples": defensive_sents[:10],
        "sentence_hotspots": sentence_hotspots,
        "n_sentence_hotspots_total": n_sentence_hotspots_total,
        "caption_hotspots": caption_hotspots,
        "table_hotspots": table_hotspots,
        "table_echo_sentences": table_echo_sentences[:15],
        "stat_clutter_sample": stat_clutter_hits[:15],
        "para_open_dump_samples": para_open_dump_samples,
        "abs_concl_shared_numbers": abs_concl_shared[:15],
        "abs_concl_lines": shared_lines,
        "section_extrema": {
            "sec_num_density_max": measured_sections[np.argmax(sec_num_vals)],
            "sec_func_word_min": measured_sections[np.argmin(sec_func_vals)],
        } if measured_sections else {},
        "table_dot_abbr_details": tab_dot_abbr_details,
        "table_long_row_parens": table_long_row_parens,
        "comma_pivot_samples": comma_pivot_samples[:12],
        "without_samples": without_samples[:10],
        "because_open_samples": because_open_samples[:10],
        "lm_sent_records": lm_sent_records,
        "spelled_frac_sample": collections.Counter(x.lower() for x in spelled_frac_hits).most_common(12),
        "degenerate_prose_flags": degenerate_prose_flags,
        "content_bigram_counts": dict(content_bigram_counts),
        "core_noun_mod_counts": {h: dict(m) for h, m in core_noun_mod_counts.items() if sum(m.values()) >= 4},
        "core_noun_tf": dict(core_noun_tf),
        "oneoff_terms_sample": oneoff_terms[:25],
        "table_echoed_numbers_sample": sorted(echoed_unique)[:25],
        "triadic_list_sample": triadic_hits[:10],
        "jumpy_paragraphs": jumpy_paras[:6],
        "mono_tokens_sample": collections.Counter(mono_tokens).most_common(20),
        "code_idents_sample": collections.Counter(code_idents).most_common(20),
        "inline_bold_sample": inline_bold_phrases[:20],
        "unexplained_acronyms": unexplained_acronyms[:20],
        "top_hyphen_compounds": collections.Counter(hyphens).most_common(15),
        "longest_captions": sorted(
            [
                {"kind": c.kind, "num": c.num, "page": c.page, "words": len(c.text.split()),
                 "nums": len(count_data_numbers(c.text, paper.citation_style)), "quote": c.text[:180]}
                for c in main_caps
            ],
            key=lambda d: -d["words"],
        )[:6],
        "tail_tackon_samples": tail_tackon_sents[:10],
        "modifier_stack_samples": collections.Counter(mod_stacks).most_common(20),
        "high_entropy_paras": high_entropy_paras[:8],
        "lower_word_counts": dict(collections.Counter(lower_alpha_words)),
        "lower_word_total": len(lower_alpha_words),
        "participle_tail_count": len(participle_hits),
        "contrastive_frame_count": len(contrastive_hits),
        "widow_lines": [
            {"zone": p.zone, "section": p.section, "page": p.page_end, "last_words": p.last_line_words, "quote": p.text[-100:]}
            for p in paper.paragraphs if p.is_widow_line
        ],
        "widow_paras": [
            {"zone": p.zone, "section": p.section, "page": p.page_end, "quote": p.text[-100:]}
            for p in paper.paragraphs if p.is_widow_para
        ],
    }

    return {"metrics": metrics, "evidence": evidence}


# Ordered metric metadata: (key, group, label, mode)
# Fidelity metrics use P5/P95 and P10/P90, with upper tails only for
# overloads and zero-inflated measurements. Info metrics are descriptive.
METRIC_SPECS = [
    # A. Number load & statistical clutter
    ("abstract_words", "numbers", "Abstract length (words)", "fidelity"),
    ("abstract_nums_per_100w", "numbers", "Abstract numeric density (/100w)", "fidelity"),
    ("body_nums_per_100w", "numbers", "Main prose numeric density (/100w)", "fidelity"),
    ("intro_nums_per_100w", "numbers", "Intro numeric density (/100w)", "fidelity"),
    ("sent_num_p90", "numbers", "Sentence numeric count P90", "fidelity"),
    ("sent_num_max", "numbers", "Max numbers in one sentence", "fidelity"),
    ("sent_num_burst_rate", "numbers", "Sentences with >=4 numbers (%)", "fidelity"),
    ("para_num_max", "numbers", "Max numbers in one paragraph", "fidelity"),
    ("para_num_burst_rate", "numbers", "Paragraphs with >=10 numbers (%)", "fidelity"),
    ("sec_num_density_max", "numbers", "Densest section numeric density (/100w)", "fidelity"),
    ("stat_clutter_per_1000w", "numbers", "Main-body CI/P90/p-value/± clutter (/1000w)", "fidelity"),
    ("spelled_num_per_1000w", "numbers", "Spelled-out percentages/decimals (/1000w)", "fidelity"),
    ("spelled_frac_per_1000w", "numbers", "Spelled-out fractions/ratios ('three fifths', /1000w)", "fidelity"),
    # B. Concept load, coined/one-off terms, code primitives & parentheticals
    ("sent_concepts_mean", "terms_code", "Mean concept/term units per sentence", "fidelity"),
    ("sent_concepts_p90", "terms_code", "Sentence concept/term units P90", "fidelity"),
    ("sent_concept_overload_pct", "terms_code", "Concept-overloaded sentences >=4 units (%)", "fidelity"),
    ("unseen_bigram_per_1000w", "terms_code", "Implicit novel 2-word compounds (2020–2023 DF=0, /1000w)", "fidelity"),
    ("unseen_rep_bigram_per_1000w", "terms_code", "Repeated novel 2-word compounds (>=2x, /1000w)", "fidelity"),
    ("coined_terms_per_1000w", "terms_code", "Coined/marked terms (/1000w)", "fidelity"),
    ("oneoff_term_pct", "terms_code", "One-off coined terms <=2 uses (%)", "fidelity"),
    ("tfidf_core_hapax_pct", "terms_code", "Core-concept one-off pre-modifier share (%)", "fidelity"),
    ("mono_char_pct", "terms_code", "Monospace/code font share (%)", "fidelity"),
    ("mono_tokens_per_1000w", "terms_code", "Monospace tokens (/1000w)", "fidelity"),
    ("code_ident_per_1000w", "terms_code", "Code-style identifiers (/1000w)", "fidelity"),
    ("inline_bold_pct", "terms_code", "Inline bold share excl. lead-ins (%)", "fidelity"),
    ("inline_bold_phrases_per_1000w", "terms_code", "Inline bold phrases (/1000w)", "fidelity"),
    ("acronym_types_per_1000w", "terms_code", "Unique non-std acronyms (/1000w)", "fidelity"),
    ("unexplained_acronym_rate", "terms_code", "Acronyms unexplained at 1st use (%, obs.)", "info"),
    ("hyphen_compound_per_1000w", "terms_code", "Hyphenated compounds (/1000w)", "fidelity"),
    ("non_cite_parens_per_100w", "terms_code", "Non-citation parentheticals (/100w)", "fidelity"),
    ("paren_char_share_pct", "terms_code", "Chars inside parentheticals (%)", "fidelity"),
    # C. Figures, tables, prose-table echo & table geometry
    ("main_figures_count", "fig_table", "Main-body figures count", "info"),
    ("main_tables_count", "fig_table", "Main-body tables count", "info"),
    ("caption_words_mean", "fig_table", "Mean caption length (words)", "fidelity"),
    ("caption_words_max", "fig_table", "Max caption length (words)", "fidelity"),
    ("cap_word_share_pct", "fig_table", "Caption share of main+caption words (%)", "fidelity"),
    ("caption_nums_per_cap", "fig_table", "Mean numbers per caption", "fidelity"),
    ("caption_metric_dims_mean", "fig_table", "Distinct metric dims per caption (obs.)", "info"),
    ("caption_metric_entropy_mean", "fig_table", "Caption metric-dim entropy (bits, obs.)", "info"),
    ("fig_subpanels_mean", "fig_table", "Mean subpanels per figure", "info"),
    ("table_cols_mean", "fig_table", "Mean columns per main table", "fidelity"),
    ("table_cols_max", "fig_table", "Max columns in one main table", "fidelity"),
    ("table_rows_mean", "fig_table", "Mean rows per main table", "fidelity"),
    ("table_rows_max", "fig_table", "Max rows in one main table", "fidelity"),
    ("table_cells_max", "fig_table", "Max cells in one main table", "fidelity"),
    ("table_numeric_cells_mean", "fig_table", "Mean numeric cells per table", "fidelity"),
    ("tab_cell_words_mean", "fig_table", "Mean alpha words per text cell in main tables", "fidelity"),
    ("tab_long_cell_pct", "fig_table", "Main-table cells w/ >=6 prose words (%)", "fidelity"),
    ("table_font_ratio", "fig_table", "Table median font / body font ratio", "fidelity"),
    ("table_row_spacing_ratio", "fig_table", "Table row vertical spacing / font ratio", "fidelity"),
    ("table_col_gap_p25_ratio", "fig_table", "Table column gap P25 / font ratio", "fidelity"),
    ("table_n_fill_colors", "fig_table", "Distinct heavy cell fills per table (historical band counts all tints)", "fidelity"),
    ("table_colored_text_pct", "fig_table", "Colored text share in main tables (%)", "fidelity"),
    ("table_hdr_dot_abbr_pct", "fig_table", "Table header cells w/ dot-abbr ('Fin.', %)", "fidelity"),
    ("table_cell_dot_abbr_pct", "fig_table", "Table cells w/ dot-abbr (%)", "fidelity"),
    ("table_row_paren_max_words", "fig_table", "Max words inside table row-label parens (obs.)", "info"),
    ("fig_words_mean", "fig_table", "Mean words inside main figures", "fidelity"),
    ("fig_nums_mean", "fig_table", "Mean numbers inside main figures", "fidelity"),
    ("fig_dot_abbr_mean", "fig_table", "Mean dot-abbrs ('Tok.') inside main figs", "fidelity"),
    ("table_num_echo_pct", "fig_table", "Main-table numbers echoed in prose (%)", "fidelity"),
    ("prose_table_echo_per_1000w", "fig_table", "Table values repeated in prose (/1000w)", "fidelity"),
    ("table_metric_dims_mean", "fig_table", "Distinct metric dims mixed per table (obs.)", "info"),
    ("table_metric_entropy_mean", "fig_table", "Table metric-dim entropy (bits, obs.)", "info"),
    # D. Citations & lineage
    ("total_references", "citations", "Total references in bibliography", "fidelity"),
    ("refs_per_main_page", "citations", "References per main-body page", "fidelity"),
    ("cites_per_1000w", "citations", "In-text citations (/1000w)", "fidelity"),
    ("cite_groups_per_1000w", "citations", "In-text citation groups (/1000w)", "fidelity"),
    ("intro_cites_per_1000w", "citations", "Intro citation density (/1000w)", "fidelity"),
    ("zero_cite_section_frac", "citations", "Non-concl. sections w/ 0 cites (%)", "fidelity"),
    ("ref_median_age_yrs", "citations", "Median reference age (years)", "fidelity"),
    ("ref_classic_5yr_pct", "citations", "Classic references >=5 yrs old (%)", "fidelity"),
    ("ref_arxiv_pct", "citations", "arXiv preprint references (%)", "fidelity"),
    ("ref_web_only_pct", "citations", "Non-venue web/URL references (%)", "fidelity"),
    ("cite_laundry_list_pct", "citations", "Citation pile-ups >=4 refs in 1 group (%)", "fidelity"),
    ("cite_max_group_size", "citations", "Max citations stacked in one group", "fidelity"),
    ("narrative_cite_pct", "citations", "Narrative citations (Author (Yr), %)", "fidelity"),
    ("cite_recite3_pct", "citations", "Core refs re-cited >=3x across body (%)", "fidelity"),
    ("cite_gini", "citations", "Citation concentration across refs (Gini)", "fidelity"),
    ("cite_top_sec_share_pct", "citations", "Citations locked in 1 top-level section (%)", "fidelity"),
    ("cite_unique_ratio_pct", "citations", "Bibliography entries cited in main body (%)", "fidelity"),
    ("rw_cite_share_pct", "citations", "Citations quarantined in Related Work (%)", "fidelity"),
    # E. Rhythm, closed-class syntax, local chaining & corpus LM (ZERO hardcoded open-class blacklists!)
    ("sent_len_mean", "prose_ai", "Mean sentence length (words)", "fidelity"),
    ("sent_len_std", "prose_ai", "Sentence length std dev (rhythm variety, words)", "fidelity"),
    ("sent_len_cv", "prose_ai", "Sentence length CV (std/mean)", "fidelity"),
    ("short_sent_frac", "prose_ai", "Short sentences <10w (%)", "fidelity"),
    ("long_sent_frac", "prose_ai", "Long analytical sentences >35w (%)", "fidelity"),
    ("para_words_mean", "prose_ai", "Mean paragraph length (words)", "fidelity"),
    ("para_words_std", "prose_ai", "Paragraph length std dev (rhythm variety, words)", "fidelity"),
    ("short_para_frac", "prose_ai", "Short paragraphs <40w (%)", "fidelity"),
    ("colon_per_1000w", "prose_ai", "Prose colons (/1000w)", "fidelity"),
    ("semicolon_per_1000w", "prose_ai", "Prose semicolons (/1000w)", "info"),
    ("emdash_per_1000w", "prose_ai", "Em/en dashes (/1000w)", "fidelity"),
    ("list_para_frac", "prose_ai", "List-item paragraphs (%)", "fidelity"),
    ("leadin_para_frac", "prose_ai", "Bold lead-in paragraphs (%)", "fidelity"),
    ("participle_tail_per_1000w", "prose_ai", "Trailing participle clauses (/1000w)", "fidelity"),
    ("sent_tail_tackon_pct", "prose_ai", "Sentences w/ tail tack-on (%)", "fidelity"),
    ("modifier_stack_per_1000w", "prose_ai", "Stacked pre-nominal modifiers (/1000w)", "fidelity"),
    ("para_metric_dims_mean", "prose_ai", "Mean metric dims mixed per para (obs.)", "info"),
    ("para_multi_dim_pct", "prose_ai", "Paragraphs mixing >=4 metric dims (%, obs.)", "info"),
    ("para_metric_entropy_mean", "prose_ai", "Paragraph metric-dim entropy (bits, obs.)", "info"),
    ("para_local_coherence", "prose_ai", "Paragraph adjacent-sent coherence (TF-IDF)", "fidelity"),
    ("para_jumpy_pct", "prose_ai", "Topic-jumping paragraphs (<0.05 cos, %)", "fidelity"),
    ("echo_delta_pct", "prose_ai", "Local content-word chaining t-1 minus t-5 (pp)", "fidelity"),
    ("contrastive_frame_per_1000w", "prose_ai", "Contrastive 'rather than/not just' (/1000w)", "fidelity"),
    ("first_person_we_per_1000w", "prose_ai", "First-person active voice 'we/our' (/1000w)", "fidelity"),
    ("func_word_alpha_pct", "prose_ai", "Function-word breathing room (% alpha)", "fidelity"),
    ("para_func_word_p10", "prose_ai", "Densest-paragraph breathing room P10 (% alpha)", "fidelity"),
    ("para_func_word_iqr", "prose_ai", "Within-paper breathing-room spread IQR", "fidelity"),
    ("sec_func_word_min", "prose_ai", "Worst-section breathing room (% alpha)", "fidelity"),
    ("aux_modal_alpha_pct", "prose_ai", "Auxiliary/modal verb share (% alpha)", "fidelity"),
    ("mean_alpha_word_len", "prose_ai", "Mean English word length (chars)", "fidelity"),
    ("causal_per_1000w", "prose_ai", "Causal/reasoning connectives (/1000w)", "fidelity"),
    ("signpost_per_1000w", "prose_ai", "Plain reader signposts (/1000w)", "fidelity"),
    ("scoreboard_per_1000w", "prose_ai", "Scoreboard shorthand ('vs./pp/X/Y', /1000w)", "fidelity"),
    ("decimal_num_pct", "prose_ai", "Prose numbers w/ decimal precision (%)", "fidelity"),
    ("commas_per_sent", "prose_ai", "Mean commas per sentence", "fidelity"),
    ("ge4_comma_sent_pct", "prose_ai", "Sentences w/ >=4 commas (%)", "fidelity"),
    ("para_open_2num_pct", "prose_ai", "Paragraphs opening w/ >=2 numbers (%)", "fidelity"),
    ("abs_concl_num_overlap", "prose_ai", "Exact numbers repeated Abstract->Conclusion", "fidelity"),
    ("hotspot_sent_pct", "prose_ai", "Localized hotspot sentences (% of all sents)", "info"),
    ("comma_pivot_pct", "prose_ai", "Mid-sentence ', while/whereas/yet' pivots (%)", "fidelity"),
    ("spatial_prep_pct", "prose_ai", "Spatial/metaphorical preposition share (%)", "fidelity"),
    ("pronoun_opener_pct", "prose_ai", "Anaphoric pronoun openers 'It/This/They' (%)", "fidelity"),
    ("bare_opener_pct", "prose_ai", "Bare determiner-less noun-phrase openers (%)", "fidelity"),
    ("gerund_opener_pct", "prose_ai", "Gerund subject openers 'Evaluating...' (%)", "fidelity"),
    ("copula_sent_pct", "prose_ai", "Plain 'is/are' explanatory clauses (%)", "fidelity"),
    ("passive_be_per_1000w", "prose_ai", "Finite passive clauses (/1000w)", "fidelity"),
    ("infinitive_to_per_1000w", "prose_ai", "Infinitive purpose clauses 'to <verb>' (/1000w)", "fidelity"),
    ("end_appendix_pct", "prose_ai", "Sentences ending w/ '(Appendix X).' punt (%)", "fidelity"),
    ("para_3to4_sent_pct", "prose_ai", "3-4 sentence paragraphs (%)", "fidelity"),
    ("indef_article_share_pct", "prose_ai", "Indefinite article share (a+an)/(a+an+the) (%)", "fidelity"),
    ("coord_sent_pct", "prose_ai", "Sentences w/ coordinating conj. (and/or/but/yet, %)", "fidelity"),
    ("nodet_sent_pct", "prose_ai", "Determiner-free >=6w sentences (%)", "info"),
    ("of_prep_share_pct", "prose_ai", "'of' share among prepositions (%)", "fidelity"),
    ("fw_bigram_sim_pct", "prose_ai", "Adjacent-sent function-word bigram Jaccard (%)", "fidelity"),
    ("article_opener_pct", "prose_ai", "Sentences opening with 'The/A/An' (%)", "fidelity"),
    ("para_first_shortest_pct", "prose_ai", "Paragraphs with strictly shortest 1st sentence (%)", "fidelity"),
    ("vague_quant_per_1000w", "prose_ai", "Non-exact quantifiers 'some/several/many' (/1000w)", "fidelity"),
    ("without_sent_pct", "prose_ai", "Sentences w/ 'without <word>' qualifiers (%)", "fidelity"),
    ("because_open_pct", "prose_ai", "Sentences opening with 'Because ...' (%)", "fidelity"),
    ("latin_abbr_sent_pct", "prose_ai", "Sentences w/ 'e.g./i.e./etc./vs.' (%)", "fidelity"),
    ("triadic_list_per_1000w", "prose_ai", "Triadic 'X, Y, and Z' lists (/1000w)", "fidelity"),
    ("word_lm_h2", "prose_ai", "2020–2023 word-bigram LM cross-entropy (bits/tok, LOO)", "fidelity"),
    ("word_lm_sent_sd", "prose_ai", "2020–2023 word-bigram LM sentence std dev (bits)", "fidelity"),
    ("vocab_surprisal_loo", "prose_ai", "2020–2023 unigram vocab surprisal (LOO)", "fidelity"),
    ("prose_zlib_2k", "prose_ai", "Prose compression ratio (2KB zlib-9, K-complexity)", "fidelity"),
    ("prose_zlib_clean_16k", "prose_ai", "Clean prose compression ratio (16KB prefix zlib-9)", "fidelity"),
    ("mattr_100", "prose_ai", "Lexical diversity MATTR-100", "fidelity"),
    # F. Macro section & visual allocation (NO appendix-size penalty)
    ("sec_head_words_mean", "macro_budget", "Mean words per top-level section heading", "fidelity"),
    ("intro_word_share_pct", "macro_budget", "Intro share of main-body words (%)", "info"),
    ("rw_word_share_pct", "macro_budget", "Related Work share of main-body words (%)", "info"),
    ("method_word_share_pct", "macro_budget", "Core Method share of main-body words (%)", "info"),
    ("eval_word_share_pct", "macro_budget", "Experiments/Eval share of main words (%)", "info"),
    ("visuals_per_main_page", "macro_budget", "Main figures + tables per main page", "info"),
    ("display_eq_per_main_page", "macro_budget", "Display equations per main page", "info"),
]
