"""Synthetic Amazon-style reviews.

This exists so the whole pipeline (train, serve, drift, retrain) can be run and
tested without downloading anything. It is NOT a substitute for real data: drop
the real Amazon reviews file in data/raw/ and the same code trains on it.

Two "domains" are provided. `food` is the base domain, `electronics` has a
different vocabulary and longer reviews, which is used to demonstrate drift.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

GENERIC_POS = [
    "absolutely love it", "works perfectly", "great quality", "highly recommend this",
    "exceeded my expectations", "very happy with this purchase", "excellent value for the price",
    "fantastic product", "would buy again", "five stars from me", "really impressed",
]
GENERIC_NEG = [
    "terrible quality", "complete waste of money", "very disappointed", "would not recommend",
    "awful experience", "poor value for the price", "do not buy this", "returned it immediately",
    "worst purchase i have made", "not worth it", "really frustrating",
]
FILLER = [
    "it arrived on time", "the packaging was standard", "i ordered this last month",
    "bought it for my family", "shipping took a few days", "i read the reviews before buying",
    "my neighbour recommended it", "i have been using it for a week", "it was on sale",
    "the seller answered my question", "i compared a few brands first", "gift for a friend",
]
NEUTRAL_CORE = [
    "it is okay, nothing special", "does the job but nothing more", "average, about what i expected",
    "some good points and some bad points", "not bad but not great either", "fine for the price, i guess",
    "mixed feelings about this one", "decent but i have seen better",
]
POS_ASIDE = ["the colour is nice though", "customer service was friendly", "delivery was fast"]
NEG_ASIDE = ["slightly overpriced", "the box was damaged", "instructions were unclear"]

DOMAINS = {
    "food": {
        "nouns": ["coffee beans", "green tea", "protein bars", "olive oil", "dog treats",
                  "pasta sauce", "granola", "dark chocolate", "peanut butter"],
        "pos": ["tastes amazing", "fresh and flavorful", "absolutely delicious", "smells wonderful"],
        "neg": ["tastes stale", "bland and watery", "smells off", "arrived expired"],
        "extra_sentences": (0, 2),
        "generic_prob": 1.0,      # how often the shared, domain-independent sentiment phrase is used
    },
    "electronics": {
        "nouns": ["bluetooth headphones", "usb charger", "laptop stand", "phone case",
                  "smart watch", "webcam", "mechanical keyboard", "wireless mouse"],
        "pos": ["battery lasts all day", "pairs instantly with my phone", "sound is crisp and clear",
                "setup took two minutes", "latency is nonexistent", "build feels premium"],
        "neg": ["battery drains fast", "keeps disconnecting", "screen cracked easily",
                "firmware update bricked it", "overheats constantly", "driver crashes every day"],
        "extra_sentences": (2, 5),
        "generic_prob": 0.3,
    },
}


def generate_reviews(n: int = 6000, domain: str = "food", seed: int = 42, label_noise: float = 0.05) -> pd.DataFrame:
    """Return a DataFrame with columns: text, rating (1-5)."""
    if domain not in DOMAINS:
        raise ValueError(f"unknown domain {domain!r}; choose from {sorted(DOMAINS)}")
    rng = np.random.default_rng(seed)
    dom = DOMAINS[domain]
    lo, hi = dom["extra_sentences"]
    rows = []
    for _ in range(n):
        roll = rng.random()
        noun = rng.choice(dom["nouns"])
        if roll < 0.10:  # neutral, 3 stars (dropped when labelling)
            parts = [f"the {noun}: {rng.choice(NEUTRAL_CORE)}"] + [str(rng.choice(FILLER)) for _ in range(int(rng.integers(lo + 1, hi + 3)))]
            text = ". ".join(parts[i] for i in rng.permutation(len(parts))) + "."
            rating = 3
        else:
            positive = roll >= 0.45  # slightly more positive than negative, like real reviews
            pool_generic = GENERIC_POS if positive else GENERIC_NEG
            pool_domain = dom["pos"] if positive else dom["neg"]
            parts = [f"bought the {noun}", str(rng.choice(pool_domain))]
            if rng.random() < dom["generic_prob"]:
                parts.append(str(rng.choice(pool_generic)))
            for _ in range(int(rng.integers(lo, hi + 1))):
                parts.append(str(rng.choice(FILLER)))
            if rng.random() < 0.30:  # contradicting aside makes the task less trivial
                parts.append(str(rng.choice(NEG_ASIDE if positive else POS_ASIDE)))
            order = rng.permutation(len(parts))
            text = ". ".join(parts[i] for i in order) + "."
            rating = int(rng.choice([5, 5, 5, 4])) if positive else int(rng.choice([1, 1, 2]))
            if rng.random() < label_noise:  # human label noise
                rating = 6 - rating
        rows.append((text, rating))
    return pd.DataFrame(rows, columns=["text", "rating"])
