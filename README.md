# 🧪 MolExplain

**An AI agent that explains molecules in plain language.**

🔗 **Live demo:** https://moiexplain.streamlit.app/

> Built for the lablab.ai Agent Stack 48 hackathon (Specialized AI Agents track).

## The problem

Tools like PubChem and RDKit return raw numbers: molecular weight, logP, TPSA, hydrogen-bond counts. For students and early-career researchers it is rarely clear what these values mean, or whether a molecule looks drug-like.

## The solution

MolExplain is an autonomous AI agent that turns a molecule's name or SMILES string into a clear, grounded explanation. Type `caffeine` or `compare ibuprofen and naproxen`, and the agent decides which tools to call, reads their results, and explains them.

## How it works

The agent is powered by Groq (`openai/gpt-oss-120b`) and runs a multi-step tool-calling loop with four tools:

| Tool | What it does |
|---|---|
| `lookup_molecule` | Fetches identity data (SMILES, formula, IUPAC name) from the PubChem API |
| `calculate_properties` | Uses RDKit to compute molecular weight, logP, TPSA, H-bond donors/acceptors, rotatable bonds, rings and QED |
| `check_drug_likeness` | Applies Lipinski's rule of five and Veber criteria and reports violations |
| `compare_molecules` | Computes Tanimoto similarity from Morgan fingerprints |

Every number in the final explanation comes from a tool result, not from the model's memory. All tool calls are shown live and in the **Agent steps** tab, so users can verify how each answer was reached.

## Features

- Accepts molecule names or SMILES strings
- Draws each structure and shows colour-coded Lipinski meters
- Properties table with CSV download
- Plain-language explanation of what the values mean
- Recovers from malformed tool calls and handles unknown molecules and invalid structures
- Explains only: declines medical advice, dosing and synthesis requests

## Tech stack

Python · Streamlit · Groq API · RDKit · PubChem PUG REST API

## Run locally

```bash
git clone [https://github.com/hareemnasir16-png/MoIExplain]
cd MoIExplain
pip install -r requirements.txt
```

Create `.streamlit/secrets.toml` (never commit this file):

```toml
GROQ_API_KEY = "gsk_your_key_here"
```

Then run:

```bash
streamlit run app.py
```

You can get a free API key from the [Groq Console](https://console.groq.com).

## Deploy on Streamlit Community Cloud

1. Push `app.py` and `requirements.txt` to a public GitHub repository.
2. Create a new app on [Streamlit Community Cloud](https://share.streamlit.io) and select `app.py`.
3. Add `GROQ_API_KEY` under **Advanced settings → Secrets**.
4. Deploy.

## Limitations

- RDKit values are calculated approximations.
- Lipinski's rule of five is a rule of thumb, not proof that a molecule works as a drug.
- Names must exist in PubChem; otherwise paste a SMILES string.
- Built for small molecules, not proteins or large biomolecules.
- For educational use only. Not medical or safety advice.

## Future work

Similar-molecule search on PubChem, ADMET-style property predictions, batch CSV input and downloadable PDF reports.
