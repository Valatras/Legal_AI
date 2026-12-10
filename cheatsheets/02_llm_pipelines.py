"""Extraction, gate, brief et vérification avec LangChain."""

from collections import Counter
from typing import Literal

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from pydantic import BaseModel, Field, model_validator

EXAMPLES = [
    ("The city installed rainwater tanks in schools to save drinking water.", 6),
    ("Solar panels now power three health centres.", 7),
    ("The football club won the championship.", None),
]

# ============================================================
# 01. MODÈLES ET PROMPT TEMPLATE
# ============================================================
# Un template sépare les instructions fixes du texte à analyser, ce qui
# facilite la réutilisation et le suivi des versions. Les variables comme
# {text} sont remplacées avant l’appel. Dans le format du TP, doublez les
# accolades pour insérer du JSON littéral.


def setup_models():
    from dotenv import load_dotenv
    from langchain_mistralai import ChatMistralAI

    load_dotenv()
    return (
        ChatMistralAI(model="ministral-3b-latest", temperature=0),
        ChatMistralAI(model="mistral-small-latest", temperature=0),
        ChatMistralAI(model="mistral-large-latest", temperature=0),
    )


def example_template():
    prompt = ChatPromptTemplate.from_messages([
        ("system", 'Extract the main SDG. Example: {{"sdg": 6}}.'),
        ("human", "<text>{text}</text>"),
    ])
    # Omettre text déclenche une KeyError à ce stade, avant tout appel.
    return prompt.invoke({"text": EXAMPLES[0][0]}).to_messages()


# ============================================================
# 02. SORTIE STRUCTURÉE ET VALIDATION PYDANTIC
# ============================================================
# Une sortie structurée fournit des champs typés aux étapes d’extraction, de
# filtrage et de routage. with_structured_output applique le schéma Pydantic.
# Field borne les valeurs et model_validator vérifie la cohérence entre
# champs.


class SDGAnalysis(BaseModel):
    actors: list[str] = Field(description="Actors explicitly named in the text")
    place: str | None = Field(default=None, description="Place if stated")
    action: str = Field(description="Action in at most 15 words")
    sdg: int | None = Field(default=None, ge=1, le=17, description="Main SDG, or null")
    confidence: Literal["low", "medium", "high"]


class SDGAnalysisWithTarget(SDGAnalysis):
    # Solution fournie dans l'exercice 2 du TP.
    target: str | None = Field(default=None, pattern=r"^\d{1,2}\.[0-9a-z]$")

    @model_validator(mode="after")
    def target_matches_sdg(self):
        # Une cible renseignée exige aussi un ODD correspondant.
        if self.target and (self.sdg is None or not self.target.startswith(f"{self.sdg}.")):
            raise ValueError("La cible doit appartenir à l’ODD.")
        return self


EXTRACT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Extract only facts stated in the text. Return null if no SDG clearly applies."),
    ("human", "<text>{text}</text>"),
])


def example_extract(llm, text, schema=SDGAnalysis, config=None):
    # Utilisez tiny de setup_models() au §01, ou small pour le schéma avec
    # cible.
    chain = (EXTRACT_PROMPT | llm.with_structured_output(schema)).with_config(tags=["step:extract"])
    return chain.invoke({"text": text}, config=config)


# ============================================================
# 03. CHAINING — GATE, ROUTING, BRIEF ET VÉRIFICATION
# ============================================================
# Le pipeline enrichit progressivement l’état avec l’analyse, le brief et le
# verdict. assign préserve les champs existants et RunnableLambda choisit la
# branche, y compris un arrêt anticipé. L’extraction, la rédaction et la
# vérification s’exécutent dans cet ordre, car chacune exploite le résultat
# précédent. Le verdict reste un jugement du modèle.

FAMILY_OF = {
    **dict.fromkeys((1, 2, 3, 4, 5), "People"),
    **dict.fromkeys((7, 8, 9, 10, 11), "Prosperity"),
    **dict.fromkeys((6, 12, 13, 14, 15), "Planet"),
    **dict.fromkeys((16, 17), "Peace and partnership"),
}
FOCUS = {
    "People": "beneficiaries and living conditions",
    "Prosperity": "economy, infrastructure and access",
    "Planet": "resources, ecosystems and magnitude of effects",
    "Peace and partnership": "institutions, transparency and participation",
}
BRIEF_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Write an SDG {sdg} brief focusing on {focus}. Use only stated facts. "
               "Write at most 80 words, then one measurable 'Indicator to follow' line."),
    ("human", "<text>{text}</text>"),
])
CHECK_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Check whether every factual claim in the brief is supported by the source."),
    ("human", "<text>{text}</text>\n<brief>{brief}</brief>"),
])


class Verdict(BaseModel):
    grounded: bool
    unsupported_claims: list[str] = Field(default_factory=list)


def gate(analysis, *, escalate_low_confidence=False):
    if analysis.sdg is None:
        return "no SDG identified"
    if escalate_low_confidence and analysis.confidence == "low":
        return "low confidence: send to a human"  # Variante de l'exercice 3.


def build_pipeline(tiny, small, *, escalate_low_confidence=False):
    # Utilisez les modèles construits par setup_models() au §01.
    extract = (EXTRACT_PROMPT | tiny.with_structured_output(SDGAnalysis)).with_config(tags=["step:extract"])
    brief = (BRIEF_PROMPT | small | StrOutputParser()).with_config(tags=["step:brief"])
    verify = (CHECK_PROMPT | tiny.with_structured_output(Verdict)).with_config(tags=["step:verify"])

    def route(state):
        analysis = state["analysis"]
        stopped = gate(analysis, escalate_low_confidence=escalate_low_confidence)
        if stopped:
            return {**state, "stopped": stopped}
        focus = FOCUS[FAMILY_OF[analysis.sdg]]
        focused_brief = RunnablePassthrough.assign(
            sdg=lambda _: analysis.sdg, focus=lambda _: focus
        ) | brief
        return RunnablePassthrough.assign(brief=focused_brief) | RunnablePassthrough.assign(verdict=verify)

    return RunnablePassthrough.assign(analysis=extract) | RunnableLambda(route)


# Pour essayer le pipeline, appelez build_pipeline(tiny, small).invoke({"text":
# EXAMPLES[0][0]}).


# ============================================================
# 04. PARALLÉLISATION ET VOTE
# ============================================================
# Pour rédiger des sections indépendantes ou faire voter plusieurs
# formulations, RunnableParallel lance plusieurs branches sur la même entrée.
# Une boucle de invoke attend chaque réponse, tandis que batch parallélise les
# entrées. La concurrence peut réduire le temps écoulé et conserve le même
# nombre d’appels.


class SDGOnly(BaseModel):
    sdg: int | None = Field(default=None, ge=1, le=17)


def example_sections(tiny, text, *, parallel=True):
    # Utilisez tiny du §01. max_concurrency borne le nombre de tâches
    # simultanées.
    instructions = {
        "summary": "Summarise the text in one sentence.",
        "risks": "Name one possible negative side effect.",
        "indicator": "Propose one measurable indicator.",
    }
    branches = {}
    for step, instruction in instructions.items():
        prompt = ChatPromptTemplate.from_messages([("system", instruction), ("human", "{text}")])
        branches[step] = (prompt | tiny | StrOutputParser()).with_config(tags=[f"step:{step}"])
    inputs = {"text": text}
    if parallel:
        return RunnableParallel(branches).invoke(inputs, config={"max_concurrency": 3})
    return {step: chain.invoke(inputs) for step, chain in branches.items()}


def example_vote(tiny, text, config=None):
    # Utilisez tiny du §01. Comparez ce vote à un seul votant avec l’accuracy de
    # la fiche 05.
    instructions = [
        "Return the single main SDG or null.",
        "As a UN analyst, pick the goal best served by the action, or null.",
        "Consider who benefits. Return the main goal number, or null.",
    ]
    branches = {}
    for index, instruction in enumerate(instructions):
        prompt = ChatPromptTemplate.from_messages([("system", instruction), ("human", "{text}")])
        branches[str(index)] = (prompt | tiny.with_structured_output(SDGOnly)).with_config(tags=["step:vote"])
    votes = RunnableParallel(branches).invoke({"text": text}, config=config)
    # En cas d'égalité, Counter conserve le premier label rencontré.
    return Counter(vote.sdg for vote in votes.values()).most_common(1)[0][0]


# ============================================================
# 05. PROMPT MONOLITHIQUE OU PIPELINE
# ============================================================
# Un prompt monolithique confie les mêmes tâches au grand modèle en un seul
# appel. Comparez-le au pipeline sur les mêmes textes avec l’accuracy et les
# logs de la fiche 05. Pour des appels concurrents, mesurez aussi le temps
# écoulé de bout en bout.


class MonolithicOutput(SDGOnly):
    brief: str | None = None
    grounded: bool


def example_monolithic(large, text, config=None):
    # Utilisez large du §01 et comparez le résultat à celui du pipeline du §03.
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Identify the main SDG or return null. If an SDG applies, write an 80-word "
                   "brief with a measurable indicator and check every claim against the text."),
        ("human", "<text>{text}</text>"),
    ])
    chain = (prompt | large.with_structured_output(MonolithicOutput)).with_config(tags=["step:mono"])
    return chain.invoke({"text": text}, config=config)


# ============================================================
# 06. BONUS — EVALUATOR-OPTIMIZER
# ============================================================
# Pour améliorer un brief destiné à la lecture, partez du texte produit au §03
# et faites évaluer les trois critères. Révisez le brief à partir du retour
# structuré jusqu’à acceptation ou épuisement du nombre de révisions.


class Review(BaseModel):
    under_80_words: bool
    has_measurable_indicator: bool
    only_facts_from_text: bool
    feedback: str


def example_evaluator_optimizer(tiny, small, text, brief, max_rounds=2, config=None):
    # Utilisez tiny et small du §01. Passez le texte source et le brief produit
    # au §03 après le gate.
    review_prompt = ChatPromptTemplate.from_messages([
        ("system", "Check length (at most 80 words), measurable indicator and source support."),
        ("human", "<text>{text}</text>\n<brief>{brief}</brief>"),
    ])
    revise_prompt = ChatPromptTemplate.from_messages([
        ("system", "Revise the brief using the feedback and only facts from the text. "
                   "Keep at most 80 words and end with a measurable indicator."),
        ("human", "<text>{text}</text>\n<brief>{brief}</brief>\n<feedback>{feedback}</feedback>"),
    ])
    review_chain = (review_prompt | tiny.with_structured_output(Review)).with_config(tags=["step:review"])
    revise_chain = (revise_prompt | small | StrOutputParser()).with_config(tags=["step:revise"])
    reviews = []
    # Réévaluer la dernière révision pour que le dernier verdict décrive le brief renvoyé.
    for round_index in range(max_rounds + 1):
        inputs = {"text": text, "brief": brief}
        review = review_chain.invoke(inputs, config=config)
        reviews.append(review)
        if review.under_80_words and review.has_measurable_indicator and review.only_facts_from_text:
            break
        if round_index == max_rounds:
            break
        brief = revise_chain.invoke({**inputs, "feedback": review.feedback}, config=config)
    return brief, reviews
