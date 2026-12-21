"""Write tools/annotation_examples.jsonl: worked examples for the hand-labelling guide.

Each post is pseudonymised and tokenised with the project code, so it looks exactly like a
to_label post. Entities are given as (text, label) in order of appearance and mapped to token
spans here. The rules are in docs/annotation_guide.md. Run: uv run python tools/make_annotation_examples.py
"""

from __future__ import annotations

import json
from pathlib import Path

from nerproj.data.social import pseudonymise
from nerproj.data.tokenize import tokenize

OUT = Path(__file__).with_name("annotation_examples.jsonl")

# (lang, text, [(entity text, label), ...] in order of appearance, note)
EXAMPLES = [
    # ---------------------------------------------------------------- Danish
    ("da", "@nogen statsminister Mette Frederiksen besøgte Aarhus i går sammen med fru Hansen",
     [("Mette Frederiksen", "PERSON"), ("Aarhus", "GPE"), ("i går", "DATE"), ("Hansen", "PERSON")],
     "<USER> is never an entity. Titles (statsminister, fru, hr., advokat) stay outside. "
     "'i går' includes 'i' (one word in English: yesterday)."),
    ("da", "Danmarks landshold slog Sverige, og danskerne festede i København",
     [("Danmarks", "GPE"), ("Sverige", "GPE"), ("danskerne", "NORP"), ("København", "GPE")],
     "Genitive -s is part of the token, so tag the whole token. Nationality nouns are NORP."),
    ("da", "Jeg stemmer på Venstre, men mange socialdemokrater er uenige. Socialdemokratiet har flere "
     "mandater i Folketinget end Radikale Venstre",
     [("Venstre", "ORG"), ("socialdemokrater", "NORP"), ("Socialdemokratiet", "ORG"),
      ("Folketinget", "ORG"), ("Radikale Venstre", "ORG")],
     "Party names are ORG; members/supporters of a party are NORP."),
    ("da", "Hun taler dansk og engelsk, men de danske medier skriver kun om hende på tysk",
     [("dansk", "LANGUAGE"), ("engelsk", "LANGUAGE"), ("danske", "NORP"), ("tysk", "LANGUAGE")],
     "Same word, two labels: the language is LANGUAGE, 'Danish' as nationality is NORP."),
    ("da", "Så du det på Facebook? Jeg skrev det fra min Samsung Galaxy S24",
     [("Facebook", "ORG"), ("Samsung Galaxy S24", "PRODUCT")],
     "Platforms and online services are ORG, also when used (på Facebook): PRODUCT is objects, "
     "not services. The phone is a PRODUCT."),
    ("da", "Politiet og regeringen svarede ikke, og kommunen henviser til Aarhus Kommune og DR",
     [("Politiet", "ORG"), ("Aarhus Kommune", "GPE"), ("DR", "ORG")],
     "Unique named institutions are ORG (Politiet, Folketinget, Højesteret, DR). Generic nouns "
     "(regeringen, kommunen, staten) are not entities. A named municipality is GPE."),
    ("da", "Mødet er den 5. maj 2025 kl. 15.30 og varer 3 timer. Vi ses i weekenden eller i maj",
     [("den 5. maj 2025", "DATE"), ("kl. 15.30", "TIME"), ("3 timer", "TIME"), ("i weekenden", "DATE"),
      ("maj", "DATE")],
     "'den' before a date is inside (OntoNotes: 'the 5th'). 'kl.' is inside TIME. Durations under a day are TIME, a day or "
     "more is DATE. 'i' is inside only for fixed adverbs (i dag/går/morgen/år/aften/weekenden), "
     "not before a month or year (i maj, i 2018)."),
    ("da", "Billetten kostede 2.000 kr., altså 20 % mere end sidste år",
     [("2.000 kr.", "MONEY"), ("20 %", "PERCENT"), ("sidste år", "DATE")],
     "Currency and % / procent / pct. are inside the span, including the abbreviation dot."),
    ("da", "Hun kom på 1. pladsen som den første kvinde, og der var 12 deltagere, to dommere og én hund",
     [("1.", "ORDINAL"), ("første", "ORDINAL"), ("12", "CARDINAL"), ("to", "CARDINAL"),
      ("én", "CARDINAL")],
     "The dot of a Danish ordinal is inside. 'en/et' as an article is not a number; 'én' is."),
    ("da", "Vi kørte 300 km til Skagen, gik ud på Grenen og så Vesterhavet. Bilen vejer 1,5 ton",
     [("300 km", "QUANTITY"), ("Skagen", "GPE"), ("Grenen", "LOC"), ("Vesterhavet", "LOC"),
      ("1,5 ton", "QUANTITY")],
     "Towns are GPE; natural places, seas and regions are LOC. Number + unit is QUANTITY."),
    ("da", "Nyhavn og Kastrup Lufthavn var fyldt, og Storebæltsbroen var lukket",
     [("Nyhavn", "FAC"), ("Kastrup Lufthavn", "FAC"), ("Storebæltsbroen", "FAC")],
     "Streets, squares, buildings, airports, bridges = FAC."),
    ("da", "Glædelig jul! Vi ses på Roskilde Festival i sommerferien og igen efter nytår. God ferie",
     [("jul", "DATE"), ("Roskilde Festival", "EVENT"), ("sommerferien", "DATE"), ("nytår", "DATE")],
     "Holidays and holiday periods are DATE (OntoNotes; DANSK's EVENT is relabelled). Named "
     "festivals are EVENT. 'ferie' on its own is not an entity."),
    ("da", "Jeg genlæser Pippi Langstrømpe, og Pippi er stadig sejere end Emil",
     [("Pippi Langstrømpe", "WORK_OF_ART"), ("Pippi", "PERSON"), ("Emil", "PERSON")],
     "The book is WORK_OF_ART; the characters are PERSON (fictional characters count)."),
    ("da", "Har nogen læst Den flyvende kuffert eller set Borgen? Jeg så den på min iPhone 15",
     [("Den flyvende kuffert", "WORK_OF_ART"), ("Borgen", "WORK_OF_ART"), ("iPhone 15", "PRODUCT")],
     "A leading article is inside when it is part of a title. Quote marks stay outside. Model "
     "numbers are part of PRODUCT."),
    ("da", "Ifølge Grundlovens § 77 og GDPR må de ikke dele det",
     [("Grundlovens § 77", "LAW"), ("GDPR", "LAW")],
     "Named laws, paragraphs and treaties are LAW, with the § reference."),
    ("da", "Københavns Universitet og Novo Nordisk samarbejder med EU, men Danmark stemte nej i FN",
     [("Københavns Universitet", "ORG"), ("Novo Nordisk", "ORG"), ("EU", "ORG"), ("Danmark", "GPE"),
      ("FN", "ORG")],
     "Only the outermost entity: 'Københavns' inside the university name is not tagged on its own. "
     "A country acting politically is still GPE."),
    ("da", "#Klimamarch i #København i dag 🙌 tjek r/Denmark https://dr.dk/nyheder",
     [("København", "GPE"), ("i dag", "DATE")],
     "Hashtags: tag the word, never the '#'. A hashtag that is not a name is not an entity. "
     "r/subreddits and <URL> are not entities."),
    ("da", "mette f og løkke var i kbh igen lol",
     [("mette f", "PERSON"), ("løkke", "PERSON"), ("kbh", "GPE")],
     "Lowercase, nicknames, abbreviations and misspellings are still entities."),
    ("da", "Han er 45 år gammel, har boet i Europa i 10 år og er muslim",
     [("45 år gammel", "DATE"), ("Europa", "LOC"), ("10 år", "DATE"), ("muslim", "NORP")],
     "Ages are DATE (with 'gammel'). Continents are LOC. Religious groups are NORP."),
    ("da", "Alle Brøndby-fans var sure over EU-beslutningen, men det tog ca. 3 timer at glemme. "
     "Mødet varede over 2 timer",
     [("Brøndby-fans", "ORG"), ("EU-beslutningen", "ORG"), ("ca. 3 timer", "TIME"), ("2 timer", "TIME")],
     "A compound with a name part is one token: give it the name's label (OntoNotes tags the name "
     "in 'U.S. - led'). Approximations (ca., omkring, næsten, mere end, mindst) are inside; "
     "'over'/'under' are outside."),
    ("da", "Ahh det regner igen, gider ikke mere",
     [],
     "No entities: still press Done, so the post counts as labelled."),
    # ---------------------------------------------------------------- English
    ("en", "@someone Mr. Joe Biden met Keir Starmer in Washington yesterday",
     [("Joe Biden", "PERSON"), ("Keir Starmer", "PERSON"), ("Washington", "GPE"),
      ("yesterday", "DATE")],
     "<USER> is never an entity. Titles (Mr., Dr., President) stay outside."),
    ("en", "Denmark's team beat the Swedes and Danish fans partied in Copenhagen",
     [("Denmark", "GPE"), ("Swedes", "NORP"), ("Danish", "NORP"), ("Copenhagen", "GPE")],
     "English possessive ' s is three tokens: tag only 'Denmark'."),
    ("en", "The Democrats lost seats but the Democratic Party still controls the Senate",
     [("Democrats", "NORP"), ("the Democratic Party", "ORG"), ("Senate", "ORG")],
     "Party = ORG, members = NORP. 'the' is inside a name of two or more words (the Democratic "
     "Party) and outside a one-word name (the Senate) and NORP (the Democrats)."),
    ("en", "She speaks Spanish and Danish but only reads the Spanish press",
     [("Spanish", "LANGUAGE"), ("Danish", "LANGUAGE"), ("Spanish", "NORP")],
     "Language = LANGUAGE, nationality adjective = NORP."),
    ("en", "Posted it on Twitter from my Toyota Corolla, Google Maps is useless and so is Netflix",
     [("Twitter", "ORG"), ("Toyota Corolla", "PRODUCT"), ("Google Maps", "ORG"), ("Netflix", "ORG")],
     "Platforms and online services are ORG (PRODUCT is objects, not services). Vehicles, "
     "devices, foods and other objects are PRODUCT."),
    ("en", "The government and the police said nothing, but the NYPD did",
     [("NYPD", "ORG")],
     "Generic 'the government', 'the police' are not entities; named agencies are ORG."),
    ("en", "The meeting is on July 4th, 2024 at 3:30pm and lasts two hours. See you this weekend",
     [("July 4th, 2024", "DATE"), ("3:30pm", "TIME"), ("two hours", "TIME"),
      ("this weekend", "DATE")],
     "Relative dates include this/last/next. Durations under a day are TIME."),
    ("en", "Tickets were $45, about 12% more than last year, and the stadium cost €2 billion",
     [("$45", "MONEY"), ("12%", "PERCENT"), ("last year", "DATE"), ("€2 billion", "MONEY")],
     "Currency symbol and scale words (million, bn) are inside MONEY."),
    ("en", "She finished 1st, the third time she won. 12 runners and one dog took part",
     [("1st", "ORDINAL"), ("third", "ORDINAL"), ("12", "CARDINAL"), ("one", "CARDINAL")],
     "'one' as a number is CARDINAL; 'a/an' is not."),
    ("en", "We drove 300 miles to the Grand Canyon via Lake Tahoe with 2 kg of snacks",
     [("300 miles", "QUANTITY"), ("Grand Canyon", "LOC"), ("Lake Tahoe", "LOC"), ("2 kg", "QUANTITY")],
     "Natural places are LOC; 'the' stays outside."),
    ("en", "Landed at JFK Airport, walked over the Brooklyn Bridge to Times Square",
     [("JFK Airport", "FAC"), ("Brooklyn Bridge", "FAC"), ("Times Square", "FAC")],
     "Airports, bridges, squares, buildings = FAC."),
    ("en", "Merry Christmas! Hurricane Milton ruined our Super Bowl party, and Ramadan starts soon. "
     "Never forget 9/11",
     [("Christmas", "DATE"), ("Hurricane Milton", "EVENT"), ("Super Bowl", "EVENT"),
      ("Ramadan", "DATE"), ("9/11", "EVENT")],
     "Holidays and holiday seasons are DATE (OntoNotes). Named storms, sports events, wars and "
     "one-off historical events (9/11) are EVENT."),
    ("en", "Rewatched The Dark Knight, Batman and the Joker are perfect in it",
     [("The Dark Knight", "WORK_OF_ART"), ("Batman", "PERSON"), ("Joker", "PERSON")],
     "Fictional characters are PERSON; the film title is WORK_OF_ART."),
    ("en", "Just watched The Godfather, then played \"Bohemian Rhapsody\" on my iPhone 15",
     [("The Godfather", "WORK_OF_ART"), ("Bohemian Rhapsody", "WORK_OF_ART"),
      ("iPhone 15", "PRODUCT")],
     "'The' is inside when part of the title; quote marks are outside."),
    ("en", "The First Amendment and Section 230 protect this, unlike the GDPR",
     [("The First Amendment", "LAW"), ("Section 230", "LAW"), ("GDPR", "LAW")],
     "Outermost only: 'First' inside a law name is not ORDINAL. 'The' is inside the two-word "
     "name, 'the' before the one-word GDPR is outside."),
    ("en", "The University of Copenhagen and Microsoft are working with the UN",
     [("The University of Copenhagen", "ORG"), ("Microsoft", "ORG"), ("UN", "ORG")],
     "Outermost only: 'Copenhagen' inside the university name is not tagged on its own. 'The' is "
     "inside the multi-word name, outside the abbreviation (the UN)."),
    ("en", "About 40 Iranian-backed fighters left after the U.S.-led strike, more than 3 hours later",
     [("About 40", "CARDINAL"), ("Iranian-backed", "NORP"), ("U.S.", "GPE"),
      ("more than 3 hours later", "TIME")],
     "Approximations (about, almost, more than, at least, up to) are inside; 'over'/'under' are "
     "outside. A hyphen compound that our tokenizer keeps as one token gets the name's label "
     "(Iranian-backed); where it splits the hyphen, tag only the name (U.S.)."),
    ("en", "#ClimateStrike in #London today, see r/unitedkingdom https://bbc.co.uk/news",
     [("London", "GPE"), ("today", "DATE")],
     "Tag the word, not '#'. r/subreddits and <URL> are not entities."),
    ("en", "lol trump and elon in nyc again",
     [("trump", "PERSON"), ("elon", "PERSON"), ("nyc", "GPE")],
     "Lowercase and short forms are still entities."),
    ("en", "He's 45 years old, lived in Europe for 10 years, a Catholic who votes Republican",
     [("45 years old", "DATE"), ("Europe", "LOC"), ("10 years", "DATE"), ("Catholic", "NORP"),
      ("Republican", "NORP")],
     "Ages and durations of a day or more are DATE. Continents are LOC. 'Republican' as an "
     "adjective is NORP."),
    ("en", "ugh, can't be bothered with this anymore",
     [],
     "No entities: still press Done."),
]


def build(i: int, lang: str, text: str, ents: list[tuple[str, str]], note: str) -> dict:
    text = pseudonymise(text)
    tokens, offsets = tokenize(text)
    ner, pos = [], 0
    for ent, label in ents:
        cs = text.index(ent, pos)
        ce = pos = cs + len(ent)
        idx = [k for k, (a, b) in enumerate(offsets) if a >= cs and b <= ce]
        if not idx or offsets[idx[0]][0] != cs or offsets[idx[-1]][1] != ce:
            raise ValueError(f"{ent!r} does not align with token boundaries in {text!r}")
        ner.append([idx[0], idx[-1], label])
    return {
        "id": f"guide_{lang}-{i:02d}", "source": "guide", "lang": lang, "platform": "example",
        "double": False, "annotator": "GUIDE", "tokenized_text": tokens, "ner": ner, "note": note,
    }


def main() -> None:
    counts: dict[str, int] = {"da": 0, "en": 0}
    rows = []
    for lang, text, ents, note in EXAMPLES:
        counts[lang] += 1
        rows.append(build(counts[lang], lang, text, ents, note))
    with OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    labels = {s[2] for r in rows for s in r["ner"]}
    print(f"wrote {len(rows)} examples to {OUT}; labels covered: {len(labels)}/18")


if __name__ == "__main__":
    main()
