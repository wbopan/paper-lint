"""Venue slices shared by the baseline builders and CLI."""

ML = ("ICML", "NeurIPS", "ICLR")
NLP = ("ACL", "EMNLP", "NAACL")
SYSTEMS = ("OSDI", "NSDI")
VENUES = {
    "all": ML + NLP,
    "ml": ML,
    "nlp": NLP,
    "acl_award": NLP,
    "iclr_oral": ("ICLR",),
    "two_col_ai": ("ICML", *NLP),
    "systems": SYSTEMS,
    "all_venues": ML + NLP + SYSTEMS,
}


def slices(papers):
    return {name: [p for p in papers if p["venue"] in venues] for name, venues in VENUES.items()}
