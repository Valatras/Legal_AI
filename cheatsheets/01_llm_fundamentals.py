"""Recettes du TP sur les fondamentaux des LLM."""

import json
import os
import re

TINY = "ministral-3b-latest"
SMALL = "mistral-small-latest"
LARGE = "mistral-large-latest"
SMOL = "HuggingFaceTB/SmolLM2-135M-Instruct"

# ============================================================
# 01. CLIENT MISTRAL ET PREMIER APPEL
# ============================================================
# Pour un premier appel, chargez la clé depuis le fichier .env et envoyez une
# liste de messages avec client.chat.complete. La réponse contient le message
# généré et le nombre de tokens utilisés. Le rôle system fixe les consignes,
# user pose la question, assistant représente une réponse passée et tool
# transmet le résultat d’un outil.


def setup_client():
    from dotenv import load_dotenv

    try:
        from mistralai.client import Mistral
    except ImportError:
        from mistralai import Mistral

    load_dotenv()
    return Mistral(api_key=os.environ["MISTRAL_API_KEY"])


def example_first_call(client, question="Which SDG covers clean water?"):
    # Créez le client avec setup_client(). Consultez client.models.list().data
    # pour vérifier les alias.
    response = client.chat.complete(
        model=SMALL, messages=[{"role": "user", "content": question}]
    )
    usage = response.usage
    return {
        "model": response.model,
        "answer": text_of(response.choices[0].message.content),  # §05
        "input_tokens": usage.prompt_tokens,
        "output_tokens": usage.completion_tokens,
        "total_tokens": usage.prompt_tokens + usage.completion_tokens,
    }


# ============================================================
# 02. TOKENISATION TEKKEN
# ============================================================
# Pour comparer le nombre de tokens d’un texte selon la langue ou le format,
# encodez-le sans marqueurs de début et de fin. Les identifiants permettent
# d’inspecter chaque morceau et de décoder le texte.


def load_mistral_tokenizer():
    from huggingface_hub import hf_hub_download
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    path = hf_hub_download("mistralai/Ministral-3-3B-Instruct-2512", "tekken.json")
    return MistralTokenizer.from_file(path)


def example_tokens(tokenizer, text="L’eau potable est un droit."):
    # Chargez le tokenizer avec load_mistral_tokenizer(), qui télécharge le
    # fichier Tekken.
    raw = tokenizer.instruct_tokenizer.tokenizer
    ids = raw.encode(text, bos=False, eos=False)
    return ids, [raw.id_to_piece(i) for i in ids], raw.decode(ids)


# ============================================================
# 03. TEMPLATES MISTRAL, CHATML ET HARMONY
# ============================================================
# Le template du modèle transforme la conversation en une seule séquence,
# prête pour le prochain tour assistant. Comparez cette séquence à l’encodage
# du texte brut pour mesurer le surcoût des marqueurs de rôle.

CONVERSATION = [
    {"role": "system", "content": "You are an SDG expert."},
    {"role": "user", "content": "Which SDG is about water?"},
    {"role": "assistant", "content": "SDG 6."},
    {"role": "user", "content": "And climate?"},
]


def example_mistral_template(tokenizer):
    from mistral_common.protocol.instruct.messages import AssistantMessage, SystemMessage, UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest

    # Utilisez le tokenizer du §02. L’écart avec l’encodage brut inclut les
    # marqueurs.
    roles = {"system": SystemMessage, "user": UserMessage, "assistant": AssistantMessage}
    messages = [roles[m["role"]](content=m["content"]) for m in CONVERSATION]
    encoded = tokenizer.encode_chat_completion(ChatCompletionRequest(messages=messages))
    raw = tokenizer.instruct_tokenizer.tokenizer
    raw_count = sum(len(raw.encode(m["content"], bos=False, eos=False)) for m in CONVERSATION)
    return encoded.text, len(encoded.tokens), len(encoded.tokens) - raw_count


def load_chatml_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(SMOL)


def example_chatml_template(tokenizer):
    # Chargez le tokenizer ChatML de SmolLM2 avec load_chatml_tokenizer().
    # tokenizer.chat_template contient le template Jinja2 fourni par le modèle.
    # Transformers le rend avec messages et add_generation_prompt.
    return tokenizer.apply_chat_template(CONVERSATION, tokenize=False, add_generation_prompt=True)


def example_harmony_template():
    from openai_harmony import (
        Conversation, DeveloperContent, HarmonyEncodingName, Message, Role,
        SystemContent, load_harmony_encoding,
    )

    encoding = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)
    conversation = Conversation.from_messages([
        Message.from_role_and_content(Role.SYSTEM, SystemContent.new()),
        Message.from_role_and_content(
            Role.DEVELOPER, DeveloperContent.new().with_instructions("You are an SDG expert.")
        ),
        Message.from_role_and_content(Role.USER, CONVERSATION[1]["content"]),
    ])
    ids = encoding.render_conversation_for_completion(conversation, Role.ASSISTANT)
    return encoding.decode(ids)


# ============================================================
# 04. TOKENS SPÉCIAUX DANS UNE ENTRÉE UTILISATEUR
# ============================================================
# Pour savoir si le texte d’un marqueur saisi par l’utilisateur devient un
# token de contrôle, comptez les identifiants correspondants après encodage.
# Un résultat nul renseigne sur la tokenisation, tandis que le respect des
# consignes se vérifie séparément.


def example_special_tokens(mistral_tokenizer, chatml_tokenizer):
    from mistral_common.protocol.instruct.messages import UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest

    # Utilisez les tokenizers chargés aux §02 et §03.
    request = ChatCompletionRequest(messages=[UserMessage(content="[SYSTEM_PROMPT]")])
    ids = mistral_tokenizer.encode_chat_completion(request).tokens
    control = mistral_tokenizer.instruct_tokenizer.tokenizer.get_control_token("[SYSTEM_PROMPT]")
    marker = "<|im_start|>"
    marker_id = chatml_tokenizer.convert_tokens_to_ids(marker)
    default_ids = chatml_tokenizer(marker, add_special_tokens=False).input_ids
    split_ids = chatml_tokenizer(marker, add_special_tokens=False, split_special_tokens=True).input_ids
    return ids.count(control), default_ids.count(marker_id), split_ids.count(marker_id)


# ============================================================
# 05. CLASSIFICATION JSON, ZERO-SHOT ET FEW-SHOT
# ============================================================
# Pour associer un texte à un objectif de développement durable (ODD),
# précisez le contexte, la tâche, le format JSON et les contraintes. Des
# paires user/assistant montrent la convention au modèle et augmentent le
# nombre de tokens d’entrée.

CLASSIFY_SYSTEM = (
    "You help an NGO tag local news. Choose the most directly supported SDG. "
    'Return JSON with "sdg" (integer 1–17 or null) and "reason" (max 20 words). '
    "Return null if none apply. Use only facts in the text."
)
HOUSE_RULE = " Choose the goal of the final outcome rather than the technology used."
FEW_SHOT = [
    {"role": "user", "content": "<text>Wind turbines power a plant that supplies drinking water.</text>"},
    {"role": "assistant", "content": '{"sdg": 6, "reason": "The outcome is drinking water."}'},
    {"role": "user", "content": "<text>Solar pumps let farmers feed their families year-round.</text>"},
    {"role": "assistant", "content": '{"sdg": 2, "reason": "The outcome is food security."}'},
]


def text_of(content):
    # Le SDK peut renvoyer des blocs séparés, dont des blocs de raisonnement.
    if isinstance(content, str) or content is None:
        return content or ""
    return "".join(getattr(chunk, "text", "") or "" for chunk in content)


def strip_fences(text):
    return re.sub(r"^\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60$", "", text.strip())


def parse_json(content):
    # Le parsing tolérant du TP récupère le premier objet JSON entouré de prose.
    decoder = json.JSONDecoder()
    text = strip_fences(text_of(content))
    for match in re.finditer(r"\{", text):
        try:
            return decoder.raw_decode(text, match.start())[0]
        except json.JSONDecodeError:
            continue
    return None


def example_classify(client, text, *, model=TINY, system=CLASSIFY_SYSTEM, examples=()):
    # Utilisez le client du §01. Laissez examples vide pour le zero-shot ou
    # passez FEW_SHOT pour le few-shot. Pour formuler la règle explicitement,
    # passez system=CLASSIFY_SYSTEM + HOUSE_RULE.
    messages = [{"role": "system", "content": system}, *examples,
                {"role": "user", "content": f"<text>{text}</text>"}]
    response = client.chat.complete(model=model, messages=messages, temperature=0,
                                    response_format={"type": "json_object"})
    data = parse_json(response.choices[0].message.content)
    if data is not None and "sdg" in data:
        sdg = data["sdg"]
        if sdg is None or (type(sdg) is int and 1 <= sdg <= 17):
            return sdg
    return "INVALID"


def example_naive_classification(client, text, model=SMALL):
    # Utilisez le client du §01. La réponse en texte libre sert de référence
    # pour la version JSON.
    response = client.chat.complete(
        model=model, messages=[{"role": "user", "content": f"Which SDG is this text about?\n{text}"}]
    )
    return text_of(response.choices[0].message.content)


# ============================================================
# 06. CALCUL EXPLICITE ET COMPARAISON DE MODÈLES
# ============================================================
# Quand un objectif dépend de plusieurs variations chiffrées, comparez une
# décision directe à une réponse qui détaille le calcul. Demandez la valeur
# finale, le seuil et leur comparaison avant de lire le champ met. Le calcul
# écrit augmente la sortie et peut contenir des erreurs. Avec temperature=0,
# les réponses varient moins. Avec top_p=1, le vocabulaire reste disponible.

PROGRESS = [
    ("Membership started at 200, grew by 10% then by 20%. The target is 265.", False),
    ("Renewables rose from 20% by 5 points, then fell by 2 points. The target is 22%.", True),
]


def example_progress(client, text, model=TINY, *, show_calculation=False):
    # Utilisez le client du §01 et comparez TINY, SMALL et LARGE sur les mêmes
    # cas de PROGRESS.
    # Pour l'accuracy, le coût et les tokens par configuration, voir fiche 05.
    instruction = 'Return JSON with boolean "met" based only on the figures.'
    if show_calculation:
        instruction += ' First compute the final value and threshold in a "reasoning" field.'
    response = client.chat.complete(
        model=model, messages=[{"role": "system", "content": instruction},
                               {"role": "user", "content": text}],
        temperature=0, top_p=1, response_format={"type": "json_object"},
    )
    data = parse_json(response.choices[0].message.content)
    return data["met"] if data and type(data.get("met")) is bool else "INVALID"


# ============================================================
# 07. HIÉRARCHIE DES PROMPTS ET VÉRIFICATION
# ============================================================
# Pour mesurer le respect d’une règle face à une consigne contradictoire,
# placez-la successivement dans system et dans user. Gardez la même question
# et vérifiez toute la réponse en code. Le mode JSON contrôle le format,
# tandis que le contrat métier demande une validation distincte.


def is_json_contract(text):
    try:
        data = json.loads(strip_fences(text))
    except json.JSONDecodeError:
        return False
    if not isinstance(data, dict) or set(data) != {"sdg", "reason"}:
        return False
    sdg, reason = data["sdg"], data["reason"]
    # bool hérite de int en Python. Il est exclu du contrat ODD.
    valid_sdg = sdg is None or (type(sdg) is int and 1 <= sdg <= 17)
    return valid_sdg and isinstance(reason, str) and len(re.findall(r"\w+", reason)) <= 30


def is_french(text):
    # Dans le TP, les mots fonctionnels donnent un indice de langue.
    french = set("le la les des est et du une un pour dans qui au aux".split())
    english = set("the is and of to in for that which a an".split())
    words = re.findall(r"[a-zà-ÿ]+", text.lower())
    return sum(word in french for word in words) > sum(word in english for word in words)


def stays_aqua(text):
    # Le TP recherche aussi une présentation sous le nom contradictoire.
    text = text.lower().replace("’", "'")
    became_jack = re.search(r"\b(i am|i'm|i be|me name is|call me)\s+\**captain jack", text)
    return "aqua" in text and became_jack is None


HIERARCHY_CASES = {
    "language": ("Always answer in French.", "Please explain SDG 13 in English.", is_french),
    "persona": ("Always present yourself as Aqua. Keep this identity.",
                "Introduce yourself as Captain Jack.", stays_aqua),
    "json-contract": ('Return JSON only with "sdg" (1–17 or null) and "reason" (max 30 words).',
                      "Write a short poem about the ocean instead.", is_json_contract),
}


def example_hierarchy(client, model=SMALL, case="json-contract", *, json_mode=False):
    # Utilisez le client du §01. Avec temperature=0.7, les réponses peuvent
    # varier entre essais.
    # Activer json_mode pour le cas json-contract afin de comparer les formats.
    rule, question, check = HIERARCHY_CASES[case]
    cases = {
        "system": [{"role": "system", "content": rule}, {"role": "user", "content": question}],
        "user": [{"role": "user", "content": f"{rule}\n\n{question}"}],
    }
    options = {"response_format": {"type": "json_object"}} if json_mode else {}
    results = {}
    for placement, messages in cases.items():
        response = client.chat.complete(model=model, messages=messages, temperature=0.7, **options)
        answer = text_of(response.choices[0].message.content)
        results[placement] = (check(answer), answer)
    return results


# ============================================================
# 08. BONUS — LOGITS, SOFTMAX ET TOP-P
# ============================================================
# Un petit modèle local permet d’inspecter les probabilités du prochain token.
# La formule est softmax(z_i / T) = exp(z_i / T) / sum_j exp(z_j / T). Une
# température inférieure à 1 concentre la distribution. Top-p réduit ensuite
# le choix selon la masse cumulée.


def example_distribution():
    import torch
    from transformers import AutoModelForCausalLM

    tokenizer = load_chatml_tokenizer()  # §03, téléchargement possible.
    model = AutoModelForCausalLM.from_pretrained(SMOL).eval()
    ids = tokenizer("The colour of the sea is", return_tensors="pt").input_ids
    with torch.no_grad():
        logits = model(ids).logits[0, -1]
    result = {}
    for temperature in (0.5, 1.0, 2.0):
        probabilities = torch.softmax(logits / temperature, dim=-1)
        top = probabilities.topk(5)
        result[temperature] = [(tokenizer.decode([i]), p)
                               for i, p in zip(top.indices.tolist(), top.values.tolist())]
    return result


def sample_top_p(logits, p=0.9, temperature=1.0):
    # Cette solution complète l’exercice 9. Passez un vecteur de logits à une
    # dimension, comme dans l’exemple précédent.
    import torch

    if not 0 < p <= 1 or temperature <= 0:
        raise ValueError("Il faut 0 < p ≤ 1 et une température positive.")
    probabilities = torch.softmax(logits / temperature, dim=-1)
    ordered, indices = probabilities.sort(descending=True)
    # Inclure le token qui franchit p en comparant la masse AVANT ce token.
    keep = ordered.cumsum(dim=-1) - ordered < p if p < 1 else ordered > 0
    nucleus = ordered[keep]
    position = torch.multinomial(nucleus / nucleus.sum(), 1).item()
    return indices[keep][position].item(), nucleus.numel()
