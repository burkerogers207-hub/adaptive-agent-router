"""Seeded synthetic corpus + benchmark task generation.

The corpus is a small set of topical documents with embedded facts. Benchmark
tasks are generated from the same facts, so retrieval ground truth
(``relevant_doc_ids``) is known exactly and faithfulness can be measured
without an LLM judge. Everything is seeded for reproducibility.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .types import Document

# topic -> list of (entity, fact sentence with a numeric value)
_FACTS: dict[str, list[tuple[str, str]]] = {
    "ml_platforms": [
        ("Feature Store", "The feature store serves online features with p99 latency of 12 milliseconds and supports 45000 requests per second."),
        ("Model Registry", "The model registry versions every artefact and requires two approvals before a production promotion."),
        ("Training Cluster", "The training cluster contains 256 A100 GPUs across 32 nodes with NVLink interconnect."),
        ("Experiment Tracker", "The experiment tracker logs metrics every 10 seconds and retains runs for 400 days."),
        ("Vector Index", "The vector index holds 80 million embeddings of dimension 768 with recall at 10 of 0.96."),
        ("Data Pipeline", "The streaming pipeline processes 2.3 million events per minute with exactly once semantics."),
    ],
    "finance": [
        ("ISA Allowance", "The annual ISA allowance is 20000 pounds per tax year across all ISA types combined."),
        ("Pension Annual Allowance", "The pension annual allowance is 60000 pounds including employer and employee contributions."),
        ("Capital Gains Allowance", "The capital gains tax annual exempt amount is 3000 pounds for individuals."),
        ("Stamp Duty Threshold", "Stamp duty land tax starts at 250000 pounds for a main residence purchase in England."),
        ("National Insurance", "Employee national insurance is charged at 8 percent between the primary threshold and upper earnings limit."),
        ("Student Loan Plan 2", "Plan 2 student loan repayments are 9 percent of income above 27295 pounds per year."),
    ],
    "london_transport": [
        ("Elizabeth Line", "The Elizabeth line runs 41 stations from Reading and Heathrow to Shenfield and Abbey Wood."),
        ("Tube Network", "The London Underground has 272 stations and around 402 kilometres of track."),
        ("Congestion Charge", "The congestion charge is 15 pounds per day for driving in central London during charging hours."),
        ("Oyster Cap", "The daily Oyster cap for zones 1 to 2 is 8.50 pounds for adult pay as you go travel."),
        ("Heathrow Express", "Heathrow Express takes 15 minutes from Paddington to Heathrow terminals 2 and 3."),
        ("Night Tube", "The Night Tube operates on Friday and Saturday nights on five underground lines."),
    ],
    "health": [
        ("Vitamin D", "Adults in the UK are advised to consider a daily vitamin D supplement of 10 micrograms in autumn and winter."),
        ("Blood Pressure", "Healthy blood pressure is usually below 120 over 80 millimetres of mercury."),
        ("Sleep Recommendation", "Adults generally need 7 to 9 hours of sleep per night for optimal health."),
        ("BMI Range", "A healthy body mass index range for most adults is between 18.5 and 24.9."),
        ("Exercise Guideline", "Guidelines recommend at least 150 minutes of moderate aerobic activity per week."),
        ("Hydration", "The NHS Eatwell guide suggests drinking 6 to 8 glasses of fluid per day."),
    ],
    "astronomy": [
        ("Speed of Light", "The speed of light in vacuum is 299792 kilometres per second."),
        ("Earth Orbit", "Earth orbits the Sun at an average distance of 149.6 million kilometres."),
        ("Moon Distance", "The Moon is on average 384400 kilometres from Earth and recedes about 3.8 centimetres per year."),
        ("Jupiter Mass", "Jupiter is about 318 times the mass of Earth and has a day of roughly 10 hours."),
        ("Milky Way", "The Milky Way contains an estimated 100 to 400 billion stars."),
        ("Solar Surface", "The surface temperature of the Sun is approximately 5505 degrees Celsius."),
    ],
    "computing_history": [
        ("First Programmer", "Ada Lovelace published the first algorithm intended for a computer in 1843."),
        ("Transistor", "The transistor was demonstrated at Bell Labs in December 1947 by Bardeen Brattain and Shockley."),
        ("World Wide Web", "Tim Berners-Lee proposed the World Wide Web at CERN in 1989 and released the first browser in 1991."),
        ("Linux Kernel", "Linus Torvalds announced the Linux kernel in August 1991 as a free operating system kernel."),
        ("Deep Blue", "IBM Deep Blue defeated Garry Kasparov in a six game match in May 1997."),
        ("Transformer Paper", "The transformer architecture was introduced in the 2017 paper Attention Is All You Need."),
    ],
}

_FILLER = (
    "This document is part of the internal knowledge base and is reviewed quarterly. "
    "Related procedures are documented separately by the owning team. "
    "Figures may change after each review cycle and should be checked before external use."
)


def build_corpus(seed: int = 7) -> list[Document]:
    rng = np.random.default_rng(seed)
    docs: list[Document] = []
    for topic, facts in _FACTS.items():
        for i, (entity, fact) in enumerate(facts):
            # Distractor sentences from sibling facts make retrieval non-trivial.
            siblings = [f for j, (_, f) in enumerate(facts) if j != i]
            distractors = " ".join(rng.choice(siblings, size=2, replace=False))
            docs.append(Document(
                doc_id=f"{topic}-{i}",
                title=f"{entity} — {topic.replace('_', ' ')}",
                text=f"{fact} {distractors} {_FILLER}",
                topic=topic,
            ))
    return docs


@dataclass
class BenchmarkTask:
    query: str
    gold_answer: str
    difficulty: float            # 0 easy .. 1 hard
    needs_retrieval: bool
    needs_tool: bool
    relevant_doc_ids: frozenset[str] = frozenset()
    kind: str = "general"
    metadata: dict = field(default_factory=dict)


_GENERAL_QA = [
    ("What is the capital of Australia and which territory is it in?",
     "Canberra is the capital of Australia and lies in the Australian Capital Territory", 0.3),
    ("Explain the difference between precision and recall in one sentence each.",
     "Precision is the fraction of positive predictions that are correct while recall is the fraction of actual positives that are found", 0.45),
    ("Why does the sky appear blue during the day?",
     "Air molecules scatter short blue wavelengths of sunlight more strongly than other colours through Rayleigh scattering", 0.4),
    ("What causes the seasons on Earth?",
     "The tilt of Earth rotational axis relative to its orbit changes solar angle and day length through the year", 0.35),
    ("Summarise what a p-value means in hypothesis testing.",
     "A p-value is the probability of observing data at least as extreme if the null hypothesis were true", 0.55),
    ("How does a transformer use attention to process a sequence?",
     "Attention computes weighted combinations of value vectors where weights come from query key similarity", 0.7),
    ("What is the difference between a stack and a queue data structure?",
     "A stack is last in first out while a queue is first in first out", 0.25),
    ("Why do we normalise features before training many ML models?",
     "Normalisation puts features on comparable scales so optimisation and distance based methods are not dominated by large magnitude features", 0.5),
]


def generate_tasks(n: int, seed: int = 42, corpus: list[Document] | None = None) -> list[BenchmarkTask]:
    """Generate a mixed stream: retrieval QA, tool/math, general knowledge.

    The mix is deliberately heterogeneous — that heterogeneity is what makes
    routing valuable. A homogeneous stream would make 'always strong' optimal.
    """
    rng = np.random.default_rng(seed)
    corpus = corpus or build_corpus()
    by_topic: dict[str, list[Document]] = {}
    for d in corpus:
        by_topic.setdefault(d.topic, []).append(d)
    topics = sorted(by_topic)
    tasks: list[BenchmarkTask] = []

    for _ in range(n):
        u = rng.random()
        if u < 0.42:  # retrieval QA
            topic = topics[rng.integers(len(topics))]
            doc = by_topic[topic][rng.integers(len(by_topic[topic]))]
            entity = doc.title.split(" — ")[0]
            fact = _FACTS[topic][int(doc.doc_id.split("-")[-1])][1]
            hard = rng.random() < 0.4
            query = (
                f"According to the internal knowledge base, what are the key figures for {entity}? "
                f"Compare with related {topic.replace('_', ' ')} entries and cite sources."
                if hard else
                f"What does the knowledge base say about {entity}?"
            )
            tasks.append(BenchmarkTask(
                query=query, gold_answer=fact,
                difficulty=float(rng.uniform(0.55, 0.95) if hard else rng.uniform(0.25, 0.6)),
                needs_retrieval=True, needs_tool=False,
                relevant_doc_ids=frozenset({doc.doc_id}), kind="retrieval",
            ))
        elif u < 0.68:  # tool / arithmetic
            a, b, c = (int(rng.integers(120, 9800)), int(rng.integers(3, 48)), int(rng.integers(15, 900)))
            expr = f"{a} * {b} + {c}"
            answer = a * b + c
            tasks.append(BenchmarkTask(
                query=f"Calculate exactly: {expr}. Show the result.",
                gold_answer=f"The exact result of {expr} is {answer}",
                difficulty=float(rng.uniform(0.3, 0.8)),
                needs_retrieval=False, needs_tool=True, kind="tool",
                metadata={"expression": expr, "answer": answer},
            ))
        else:  # general knowledge, varying difficulty
            q, gold, base_d = _GENERAL_QA[rng.integers(len(_GENERAL_QA))]
            tasks.append(BenchmarkTask(
                query=q, gold_answer=gold,
                difficulty=float(min(0.98, max(0.05, base_d + rng.normal(0, 0.12)))),
                needs_retrieval=False, needs_tool=False, kind="general",
            ))
    return tasks
