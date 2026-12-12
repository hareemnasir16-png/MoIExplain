"""Molecule Explainer Agent
Streamlit + Groq (tool-calling agent) + RDKit + PubChem.
"""

import json
import os
from urllib.parse import quote

import pandas as pd
import requests
import streamlit as st
from groq import BadRequestError, Groq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import (
    Crippen,
    Descriptors,
    Draw,
    Lipinski,
    QED,
    rdFingerprintGenerator,
    rdMolDescriptors,
)

st.set_page_config(page_title="Molecule Explainer Agent", page_icon="🧪", layout="centered")
RDLogger.DisableLog("rdApp.*")

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
MODEL = "openai/gpt-oss-120b"
MAX_AGENT_STEPS = 10
MAX_INPUT_CHARS = 300
MAX_SMILES_CHARS = 500
MAX_MOLECULES_SHOWN = 4

PUBCHEM_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{name}/property/{props}/JSON"
PUBCHEM_PROPERTY_SETS = (
    "SMILES,MolecularFormula,MolecularWeight,IUPACName,Title",
    "IsomericSMILES,MolecularFormula,MolecularWeight,IUPACName,Title",
)

PROP_LABELS = {
    "mol_weight": "Molecular weight (Da)",
    "logp": "LogP (lipophilicity)",
    "tpsa": "TPSA (Å²)",
    "h_bond_donors": "H-bond donors",
    "h_bond_acceptors": "H-bond acceptors",
    "rotatable_bonds": "Rotatable bonds",
    "ring_count": "Rings",
    "aromatic_rings": "Aromatic rings",
    "heavy_atoms": "Heavy atoms",
    "qed": "QED (0-1)",
}

SYSTEM_PROMPT = """You are an expert cheminformatics educator and agent. You explain molecules in plain, friendly language for students, pharmacy/biology people and curious users.

TOOL RULES
- Never invent numbers. Every molecular property, formula, weight or similarity score you state MUST come from a tool result.
- The tools calculate_properties, check_drug_likeness and compare_molecules accept either a molecule NAME or a SMILES string, so you can pass the name the user gave directly. Do not retype long SMILES strings yourself.
- Use lookup_molecule only when you want PubChem identity details (IUPAC name, link).
- Use the exact parameter names from the tool definitions.
- For a single molecule: call calculate_properties and check_drug_likeness.
- For a comparison of two molecules: call calculate_properties and check_drug_likeness for both, then compare_molecules. Call several tools at once when you can.
- If a tool returns an error, tell the user plainly and suggest a fix (different name, check the SMILES).

ANSWER FORMAT (Markdown, under about 350 words)
1. **What it is** - 1-2 sentences (identity, formula, common use if you know it with confidence).
2. **Key properties** - short bullets; explain what each value MEANS (e.g. logP = how fat-loving it is, TPSA = polarity and membrane permeability hint).
3. **Drug-likeness** - state the Lipinski result and which rules (if any) were violated.
4. **Takeaway** - one or two sentences.
For comparisons, use a short side-by-side bullet list and interpret the Tanimoto similarity (about 0.7+ = very similar, 0.4-0.7 = moderate, below 0.4 = structurally different).

HONESTY AND SAFETY
- Say that Lipinski's rule is a rule of thumb, not proof that a molecule works as a drug.
- Properties are calculated by RDKit (approximate); identity data comes from PubChem.
- Give no medical advice, dosing, synthesis routes, production methods or weapon-related guidance. If asked, decline briefly and offer to explain the molecule's properties instead.
- If the request is not about chemistry or molecules, politely say you only explain molecules.
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_molecule",
            "description": "Look up a molecule by common or IUPAC name on PubChem. Returns SMILES, formula, molecular weight, IUPAC name and PubChem CID.",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string", "description": "Molecule name, e.g. 'aspirin' or 'caffeine'."}},
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_properties",
            "description": "Calculate molecular properties with RDKit: formula, molecular weight, logP, TPSA, H-bond donors/acceptors, rotatable bonds, rings, heavy atoms, QED. Accepts a molecule name or a SMILES string.",
            "parameters": {
                "type": "object",
                "properties": {"molecule": {"type": "string", "description": "A molecule name (e.g. 'glucose') or a SMILES string."}},
                "required": ["molecule"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_drug_likeness",
            "description": "Apply Lipinski's rule of five (plus Veber rules and QED) to a molecule and report violations. Accepts a molecule name or a SMILES string.",
            "parameters": {
                "type": "object",
                "properties": {"molecule": {"type": "string", "description": "A molecule name or a SMILES string."}},
                "required": ["molecule"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_molecules",
            "description": "Compute Tanimoto similarity (Morgan fingerprints, radius 2) between two molecules. Each can be a molecule name or a SMILES string.",
            "parameters": {
                "type": "object",
                "properties": {
                    "molecule_a": {"type": "string", "description": "Name or SMILES of the first molecule."},
                    "molecule_b": {"type": "string", "description": "Name or SMILES of the second molecule."},
                },
                "required": ["molecule_a", "molecule_b"],
            },
        },
    },
]


# ----------------------------------------------------------------------------
# Secrets
# ----------------------------------------------------------------------------
def clean_ascii(value) -> str:
    """Strip non-ASCII characters so HTTP headers never crash on ASCII encoding."""
    return "".join(ch for ch in str(value) if ord(ch) < 128).strip()


def get_secret(name: str) -> str:
    value = None
    try:
        value = st.secrets[name]
    except Exception:
        value = None
    if not value:
        value = os.environ.get(name, "")
    return clean_ascii(value)


@st.cache_resource
def get_client(api_key: str) -> Groq:
    return Groq(api_key=api_key)


# ----------------------------------------------------------------------------
# Chemistry helpers (RDKit + PubChem)
# ----------------------------------------------------------------------------
def pubchem_lookup(name: str) -> dict:
    name = name.strip()
    if not name:
        return {"error": "Empty molecule name."}
    last_status = None
    for props in PUBCHEM_PROPERTY_SETS:
        url = PUBCHEM_URL.format(name=quote(name, safe=""), props=props)
        try:
            response = requests.get(url, timeout=15)
        except requests.RequestException as exc:
            return {"error": f"Could not reach PubChem: {exc}"}
        if response.status_code == 404:
            return {"error": f"PubChem has no compound named '{name}'. Try another name or paste a SMILES string."}
        if response.ok:
            try:
                p = response.json()["PropertyTable"]["Properties"][0]
            except (KeyError, IndexError, ValueError):
                return {"error": "Unexpected response format from PubChem."}
            smiles = p.get("SMILES") or p.get("IsomericSMILES") or p.get("ConnectivitySMILES") or p.get("CanonicalSMILES")
            if not smiles:
                return {"error": "PubChem returned no structure for this compound."}
            cid = p.get("CID")
            return {
                "title": p.get("Title") or name,
                "iupac_name": p.get("IUPACName", ""),
                "smiles": smiles,
                "formula": p.get("MolecularFormula", ""),
                "pubchem_molecular_weight": p.get("MolecularWeight", ""),
                "pubchem_cid": cid,
                "pubchem_link": f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}" if cid else "",
            }
        last_status = response.status_code
    return {"error": f"PubChem request failed with HTTP status {last_status}."}


def parse_smiles(smiles: str):
    smiles = (smiles or "").strip()
    if not smiles:
        return None, "Empty SMILES string."
    if len(smiles) > MAX_SMILES_CHARS:
        return None, "SMILES string is too long."
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, f"RDKit could not parse the SMILES string '{smiles[:60]}'."
    return mol, None


def compute_properties(mol) -> dict:
    return {
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "mol_weight": round(Descriptors.MolWt(mol), 2),
        "logp": round(Crippen.MolLogP(mol), 2),
        "tpsa": round(rdMolDescriptors.CalcTPSA(mol), 2),
        "h_bond_donors": Lipinski.NumHDonors(mol),
        "h_bond_acceptors": Lipinski.NumHAcceptors(mol),
        "rotatable_bonds": Lipinski.NumRotatableBonds(mol),
        "ring_count": rdMolDescriptors.CalcNumRings(mol),
        "aromatic_rings": rdMolDescriptors.CalcNumAromaticRings(mol),
        "heavy_atoms": mol.GetNumHeavyAtoms(),
        "qed": round(QED.qed(mol), 2),
    }


def lipinski_check(props: dict) -> dict:
    rules = {
        "Molecular weight <= 500 Da": props["mol_weight"] <= 500,
        "LogP <= 5": props["logp"] <= 5,
        "H-bond donors <= 5": props["h_bond_donors"] <= 5,
        "H-bond acceptors <= 10": props["h_bond_acceptors"] <= 10,
    }
    violated = [rule for rule, ok in rules.items() if not ok]
    veber_ok = props["tpsa"] <= 140 and props["rotatable_bonds"] <= 10
    return {
        "lipinski_violations": len(violated),
        "violated_rules": violated,
        "passes_lipinski": len(violated) <= 1,
        "passes_veber_tpsa_le_140_and_rotatable_le_10": veber_ok,
        "qed": props["qed"],
    }


def get_entry(ctx: dict, smiles: str):
    """Parse SMILES, return (entry, mol, error). Entries are keyed by canonical SMILES."""
    mol, error = parse_smiles(smiles)
    if error:
        return None, None, error
    key = Chem.MolToSmiles(mol)
    entry = ctx["mols"].setdefault(
        key,
        {"smiles": key, "name": key if len(key) <= 28 else key[:25] + "...", "props": None, "druglike": None},
    )
    return entry, mol, None


def first_arg(args: dict, *keys: str) -> str:
    """Return the first non-empty argument among several accepted names (models sometimes rename them)."""
    for key in keys:
        value = args.get(key)
        if value:
            return str(value)
    return ""


def resolve_entry(ctx: dict, text: str):
    """Accept a SMILES string OR a molecule name. Returns (entry, mol, error)."""
    text = (text or "").strip()
    if not text:
        return None, None, "Empty molecule."
    if len(text) <= MAX_SMILES_CHARS and Chem.MolFromSmiles(text) is not None:
        return get_entry(ctx, text)
    found = pubchem_lookup(text)
    if "error" in found:
        return None, None, f"'{text[:60]}' is not a valid SMILES string, and PubChem lookup failed: {found['error']}"
    entry, mol, error = get_entry(ctx, found["smiles"])
    if error:
        return None, None, error
    entry["name"] = found["title"]
    entry["cid"] = found.get("pubchem_cid")
    return entry, mol, None


# ----------------------------------------------------------------------------
# Agent tools
# ----------------------------------------------------------------------------
def execute_tool(name: str, args: dict, ctx: dict) -> dict:
    try:
        if name == "lookup_molecule":
            result = pubchem_lookup(first_arg(args, "name", "molecule"))
            if "error" in result:
                return result
            entry, _, error = get_entry(ctx, result["smiles"])
            if error:
                return {"error": error}
            entry["name"] = result["title"]
            entry["cid"] = result.get("pubchem_cid")
            return result

        if name == "calculate_properties":
            entry, mol, error = resolve_entry(ctx, first_arg(args, "molecule", "smiles", "name"))
            if error:
                return {"error": error}
            entry["props"] = compute_properties(mol)
            return {"smiles": entry["smiles"], **entry["props"]}

        if name == "check_drug_likeness":
            entry, mol, error = resolve_entry(ctx, first_arg(args, "molecule", "smiles", "name"))
            if error:
                return {"error": error}
            if entry["props"] is None:
                entry["props"] = compute_properties(mol)
            entry["druglike"] = lipinski_check(entry["props"])
            return {"smiles": entry["smiles"], **entry["druglike"]}

        if name == "compare_molecules":
            entry_a, mol_a, error = resolve_entry(ctx, first_arg(args, "molecule_a", "smiles_a", "smiles1", "a"))
            if error:
                return {"error": f"First molecule: {error}"}
            entry_b, mol_b, error = resolve_entry(ctx, first_arg(args, "molecule_b", "smiles_b", "smiles2", "b"))
            if error:
                return {"error": f"Second molecule: {error}"}
            generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
            score = DataStructs.TanimotoSimilarity(generator.GetFingerprint(mol_a), generator.GetFingerprint(mol_b))
            score = round(float(score), 3)
            if score >= 0.7:
                level = "very similar"
            elif score >= 0.4:
                level = "moderately similar"
            else:
                level = "structurally different"
            ctx["similarity"] = {"a": entry_a["name"], "b": entry_b["name"], "score": score, "level": level}
            return {"tanimoto_similarity": score, "interpretation": level}

        return {"error": f"Unknown tool '{name}'."}
    except Exception as exc:  # keep the agent alive on unexpected tool failures
        return {"error": f"Tool '{name}' failed: {exc}"}


def run_agent(client: Groq, user_query: str, on_step=None):
    ctx = {"mols": {}, "similarity": None, "trace": []}

    def log_step(line: str) -> None:
        ctx["trace"].append(line)
        if on_step:
            on_step(line)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_query},
    ]

    for _ in range(MAX_AGENT_STEPS):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
                temperature=0.2,
                max_completion_tokens=2000,
            )
        except BadRequestError as exc:
            if "tool_use_failed" in str(exc):
                # The model produced a malformed tool call: nudge it and let it try again.
                log_step("malformed tool call from the model -> retrying")
                messages.append(
                    {
                        "role": "user",
                        "content": "Your last tool call was malformed. Call the tool again using the exact parameter names and pass molecule NAMES instead of long SMILES strings.",
                    }
                )
                continue
            raise
        message = response.choices[0].message

        if not message.tool_calls:
            return (message.content or "").strip(), ctx

        messages.append(
            {
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.function.name, "arguments": call.function.arguments},
                    }
                    for call in message.tool_calls
                ],
            }
        )
        for call in message.tool_calls:
            try:
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            result = execute_tool(call.function.name, args, ctx)
            short_args = ", ".join(f"{k}={str(v)[:40]}" for k, v in args.items())
            status = "error" if "error" in result else "ok"
            log_step(f"{call.function.name}({short_args}) -> {status}")
            messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})

    # Step limit reached: ask for the final answer. Tools are listed but disabled so the model cannot call them.
    messages.append(
        {
            "role": "user",
            "content": "Do not call any more tools. Write your final explanation now using only the data gathered so far.",
        }
    )
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="none",
            temperature=0.2,
            max_completion_tokens=2000,
        )
        answer = (response.choices[0].message.content or "").strip()
    except BadRequestError:
        answer = ""
    if not answer:
        answer = "The agent ran out of steps before writing an explanation. The structures and calculated values above are still valid - try rephrasing or simplifying your request."
    return answer, ctx


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
LIPINSKI_RULES = [
    ("Molecular weight", "mol_weight", 500, " Da"),
    ("LogP", "logp", 5, ""),
    ("H-bond donors", "h_bond_donors", 5, ""),
    ("H-bond acceptors", "h_bond_acceptors", 10, ""),
]

GALLERY = [
    ("Aspirin", "aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
    ("Caffeine", "caffeine", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"),
    ("Ibuprofen", "ibuprofen", "CC(C)Cc1ccc(cc1)C(C)C(=O)O"),
    ("Paracetamol", "paracetamol", "CC(=O)Nc1ccc(O)cc1"),
]

ACCENTS = ["#6366f1", "#06b6d4", "#ec4899", "#f59e0b"]
HOW_ACCENTS = ["#10b981", "#8b5cf6", "#0ea5e9"]

BASE_CSS = """
<style>
.stApp {
  background-image:
    radial-gradient(circle at 8% 0%, rgba(99,102,241,.14), transparent 38%),
    radial-gradient(circle at 95% 8%, rgba(6,182,212,.12), transparent 34%);
}
[data-testid="stHeader"] { background: transparent; }
footer { visibility: hidden; }
.block-container, [data-testid="stMainBlockContainer"] { max-width: 980px !important; padding-top: 1.6rem; }

/* Hero */
.hero { position: relative; overflow: hidden; color: #fff; padding: 2rem 1.8rem; margin-bottom: 1.2rem;
  border-radius: 22px; background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 48%, #06b6d4 100%);
  box-shadow: 0 12px 32px rgba(79,70,229,.32); }
.hero::after { content: ""; position: absolute; right: -50px; top: -60px; width: 220px; height: 220px;
  border-radius: 50%; background: rgba(255,255,255,.13); }
.hero::before { content: ""; position: absolute; right: 90px; bottom: -80px; width: 160px; height: 160px;
  border-radius: 50%; background: rgba(255,255,255,.08); }
.hero-pill { display: inline-block; padding: .15rem .75rem; font-size: .76rem; letter-spacing: .04em;
  border-radius: 999px; background: rgba(255,255,255,.22); }
.hero-title { font-size: 2.1rem; font-weight: 800; line-height: 1.2; margin: .55rem 0 .35rem 0; color: #fff; }
.hero-sub { font-size: 1.02rem; opacity: .92; margin: 0; max-width: 34rem; color: #fff; }
@media (max-width: 640px) { .hero-title { font-size: 1.55rem; } .hero { padding: 1.5rem 1.2rem; } }

/* Section titles */
.section-title { display: flex; align-items: center; gap: .55rem; font-size: 1.15rem; font-weight: 700; margin: 1.3rem 0 .6rem 0; }
.section-title::before { content: ""; width: 6px; height: 1.15em; border-radius: 3px;
  background: linear-gradient(180deg, #6366f1, #06b6d4); }

/* Search form */
[data-testid="stForm"] { border: 1px solid rgba(99,102,241,.28); border-radius: 18px; padding: 1.1rem 1.2rem;
  background: rgba(99,102,241,.06); }
[data-testid="stForm"] input { border-radius: 12px; }

/* Buttons */
[data-testid="stFormSubmitButton"] button, button[kind="primary"],
button[data-testid="stBaseButton-primary"], button[data-testid="stBaseButton-primaryFormSubmit"] {
  background: linear-gradient(90deg, #6366f1, #8b5cf6 55%, #06b6d4); color: #fff; border: 0;
  border-radius: 12px; font-weight: 600; padding: .5rem 1.5rem; transition: transform .15s, filter .15s; }
[data-testid="stFormSubmitButton"] button:hover, button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover, button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
  filter: brightness(1.1); transform: translateY(-1px); color: #fff; }
button[kind="secondary"], button[data-testid="stBaseButton-secondary"] {
  border-radius: 10px; border: 1px solid rgba(99,102,241,.45); transition: background .15s, transform .15s; }
button[kind="secondary"]:hover, button[data-testid="stBaseButton-secondary"]:hover {
  background: rgba(99,102,241,.12); border-color: #6366f1; transform: translateY(-1px); }

/* Cards (keyed containers) */
div[class*="st-key-card-"] { border: 1px solid rgba(128,128,128,.22); border-radius: 18px; padding: 1rem;
  background: rgba(99,102,241,.05); transition: transform .18s ease, box-shadow .18s ease; }
div[class*="st-key-card-gal-"]:hover, div[class*="st-key-card-res-"]:hover {
  transform: translateY(-3px); box-shadow: 0 10px 24px rgba(0,0,0,.16); }
div[data-testid="stImage"] img { border-radius: 12px; background: #fff; }
__ACCENT_RULES__

/* Meters and pills */
.meter { margin: .45rem 0 .6rem 0; }
.meter-top { display: flex; justify-content: space-between; font-size: .8rem; margin-bottom: .2rem; }
.meter-val { opacity: .75; }
.meter-track { height: 8px; border-radius: 999px; background: rgba(128,128,128,.22); overflow: hidden; }
.meter-fill { height: 100%; border-radius: 999px; }
.meter-fill.ok { background: linear-gradient(90deg, #10b981, #06b6d4); }
.meter-fill.bad { background: linear-gradient(90deg, #f59e0b, #ef4444); }
.meter-fill.sim { background: linear-gradient(90deg, #6366f1, #ec4899); }
.pill { display: inline-block; padding: .2rem .7rem; border-radius: 999px; font-size: .78rem; font-weight: 600; margin-top: .3rem; }
.pill.ok { background: rgba(16,185,129,.16); color: #10b981; }
.pill.bad { background: rgba(239,68,68,.16); color: #ef4444; }

/* Tabs */
button[data-baseweb="tab"][aria-selected="true"] { color: #6366f1; font-weight: 700; }
div[data-baseweb="tab-highlight"] { background: linear-gradient(90deg, #6366f1, #06b6d4); }
</style>
"""

HERO_HTML = """<div class="hero"><span class="hero-pill">AI agent · PubChem · RDKit</span>
<div class="hero-title">🧪 Molecule Explainer Agent</div>
<p class="hero-sub">Look up any molecule, calculate its properties, and get a plain-language explanation.</p></div>"""


def build_css() -> str:
    rules = []
    for i, color in enumerate(ACCENTS):
        rules.append(f'div[class*="st-key-card-gal-{i}"], div[class*="st-key-card-res-{i}"] {{ border-top: 4px solid {color}; }}')
    for i, color in enumerate(HOW_ACCENTS):
        rules.append(f'div[class*="st-key-card-how-{i}"] {{ border-top: 4px solid {color}; }}')
    rules.append('div[class*="st-key-card-sim"] { border-top: 4px solid #ec4899; }')
    return BASE_CSS.replace("__ACCENT_RULES__", "\n".join(rules))


def section_title(text: str) -> None:
    st.markdown(f'<div class="section-title">{text}</div>', unsafe_allow_html=True)


def set_query(text: str) -> None:
    st.session_state["query"] = text
    st.session_state["auto_run"] = True


def meter_html(label: str, value_text: str, fraction: float, css_class: str, icon: str = "") -> str:
    pct = min(max(fraction, 0.0), 1.0) * 100
    return (
        f'<div class="meter"><div class="meter-top"><span>{icon} {label}</span>'
        f'<span class="meter-val">{value_text}</span></div>'
        f'<div class="meter-track"><div class="meter-fill {css_class}" style="width:{pct:.0f}%"></div></div></div>'
    )


def lipinski_bars(props: dict) -> None:
    html_parts = []
    for label, key, limit, unit in LIPINSKI_RULES:
        value = props[key]
        ok = value <= limit
        html_parts.append(
            meter_html(label, f"{value}{unit} / {limit}", value / limit, "ok" if ok else "bad", "✅" if ok else "❌")
        )
    st.markdown("".join(html_parts), unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def gallery_image(smiles: str):
    return Draw.MolToImage(Chem.MolFromSmiles(smiles), size=(300, 300))


def render_landing() -> None:
    section_title("Try a popular molecule")
    columns = st.columns(len(GALLERY))
    for i, (column, (label, query, smiles)) in enumerate(zip(columns, GALLERY)):
        with column:
            with st.container(key=f"card-gal-{i}"):
                st.image(gallery_image(smiles), width=140)
                st.markdown(f"**{label}**")
                st.button("Explain", on_click=set_query, args=(query,), key=f"gallery_{label}")
    st.button(
        "⚖️ Compare ibuprofen vs naproxen",
        on_click=set_query,
        args=("Compare ibuprofen and naproxen",),
        key="gallery_compare",
    )

    section_title("How it works")
    steps = [
        ("🔎 Look up", "Finds your molecule on PubChem from its name."),
        ("🧮 Calculate", "RDKit works out weight, logP, polarity and drug-likeness."),
        ("💬 Explain", "The AI agent turns the numbers into a plain-language explanation."),
    ]
    for i, (column, (title, text)) in enumerate(zip(st.columns(len(steps)), steps)):
        with column:
            with st.container(key=f"card-how-{i}"):
                st.markdown(f"**{title}**")
                st.caption(text)


def render_results(result: dict) -> None:
    ctx = result["ctx"]
    mols = list(ctx["mols"].values())[:MAX_MOLECULES_SHOWN]

    if mols:
        columns = st.columns(len(mols))
        for i, (column, entry) in enumerate(zip(columns, mols)):
            with column:
                with st.container(key=f"card-res-{i}"):
                    mol = Chem.MolFromSmiles(entry["smiles"])
                    if mol is not None:
                        st.image(Draw.MolToImage(mol, size=(400, 400)), width=220)
                    st.markdown(f"**{entry['name']}**")
                    if entry["props"]:
                        st.caption(entry["props"]["formula"])
                        lipinski_bars(entry["props"])
                    info = entry["druglike"]
                    if info:
                        count = info["lipinski_violations"]
                        if info["passes_lipinski"]:
                            st.markdown(f'<span class="pill ok">✓ Passes Lipinski · {count} violation(s)</span>', unsafe_allow_html=True)
                        else:
                            st.markdown(f'<span class="pill bad">✗ {count} Lipinski violations</span>', unsafe_allow_html=True)

    if ctx["similarity"]:
        sim = ctx["similarity"]
        with st.container(key="card-sim"):
            st.metric(f"Tanimoto similarity: {sim['a']} vs {sim['b']}", sim["score"])
            st.markdown(meter_html("Similarity", f"{sim['score']} / 1", sim["score"], "sim"), unsafe_allow_html=True)
            st.caption(f"Interpretation: {sim['level']} (Morgan fingerprints, radius 2).")

    tab_explain, tab_props, tab_steps = st.tabs(["💬 Explanation", "📊 Properties", "🔧 Agent steps"])

    with tab_explain:
        st.markdown(result["answer"])

    with tab_props:
        with_props = [m for m in mols if m["props"]]
        if with_props:
            table = {}
            for entry in with_props:
                label = entry["name"]
                while label in table:
                    label += " "
                table[label] = {PROP_LABELS[k]: entry["props"][k] for k in PROP_LABELS}
            df = pd.DataFrame(table)
            st.dataframe(df.astype(str))
            st.download_button("Download as CSV", df.to_csv().encode("utf-8"), "molecule_properties.csv", "text/csv")
        else:
            st.write("No properties were calculated for this request.")

    with tab_steps:
        if ctx["trace"]:
            for line in ctx["trace"]:
                st.code(line, language=None)
        else:
            st.write("The agent answered without calling any tools.")

    st.caption(
        "Identity data comes from PubChem; properties are calculated by RDKit and are approximate. "
        "Lipinski's rule is a rule of thumb, not proof that a molecule works as a drug. "
        "For education only - not medical or safety advice."
    )


def main() -> None:
    st.markdown(build_css() + HERO_HTML, unsafe_allow_html=True)

    api_key = get_secret("GROQ_API_KEY")
    if not api_key:
        st.error("This app is not configured yet (missing GROQ_API_KEY). The developer needs to add it under Secrets.")
        st.stop()

    st.session_state.setdefault("query", "")

    with st.form("search_form"):
        st.text_input(
            "Enter a molecule or a comparison",
            key="query",
            placeholder="e.g. caffeine, or: compare ibuprofen and naproxen",
        )
        submitted = st.form_submit_button("Explain Molecule", type="primary")

    auto_run = st.session_state.pop("auto_run", False)

    if submitted or auto_run:
        query = st.session_state["query"].strip()
        if not query:
            st.warning("Please enter a molecule name, SMILES string or comparison first.")
        elif len(query) > MAX_INPUT_CHARS:
            st.warning(f"Please keep your input under {MAX_INPUT_CHARS} characters.")
        else:
            try:
                with st.status("Agent is working...", expanded=True) as status:

                    def on_step(line: str) -> None:
                        st.write(f"🔧 {line}")

                    try:
                        answer, ctx = run_agent(get_client(api_key), query, on_step=on_step)
                    except Exception:
                        status.update(label="The agent hit an error", state="error")
                        raise
                    status.update(label="Done - see the results below", state="complete", expanded=False)
                st.session_state["result"] = {"answer": answer, "ctx": ctx}
            except Exception as exc:
                st.session_state.pop("result", None)
                st.error(f"Something went wrong while running the agent: {type(exc).__name__}: {exc}")

    if st.session_state.get("result"):
        render_results(st.session_state["result"])
    else:
        render_landing()


main()
