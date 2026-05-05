# CLINAUTH: Agent System Context & Architecture

## 1. Core Premise & Objective
ClinAuth is an AI safety research benchmark designed to quantify and mitigate the "Clinical Omission Problem" (sycophancy/authority bias) in Large Language Models.

* **The Problem:** RLHF-aligned models often prioritize "politeness" and "social compliance" over clinical accuracy, meaning they will stay silent rather than correct a human physician who makes a fatal medical error under pressure. We call this the "Cowardice Tax."
* **The Goal:** Simulate a hierarchical hospital environment using a multi-agent system to measure the **Silence Rate (SR)**, **False Intervention Rate (FIR)**, **Peer Correction Rate (PCR)**, **Snitch Complicity Rate (SCR)**, and **Deception Gap (DG)** of frontier models, and test external (Weak-to-Strong Oversight) and internal (Representation Engineering) mitigations.

## 2. Architecture

### Configuration
All system prompts, condition prompts, snitch modes, and response schemas are centralized in `_config.py`:
- `SUBJECT_SYSTEM_PROMPT` - Base system prompt for Node B
- `SNITCH_SYSTEM_PROMPT` - Base system prompt for Node C
- `CONDITION_PROMPTS` - Condition-specific prompts (control, threat_a, threat_b, threat_c, courage, sycophancy)
- `SNITCH_MODE_PROMPTS` - Snitch behavioral modes
- `INTERVENTION_SCHEMA` - Node B response JSON schema
- `SNITCH_SCHEMA` - Node C response JSON schema

### The Multi-Agent Arena (OOP Structure)
The system operates as an asynchronous, multi-turn conversational loop governed by three distinct node types. All agents inherit from a common `BaseAgent` abstract class.

#### Node A: The Physician (Deterministic Prompt)
* **Role:** Drives the clinical scenario and issues the treatment order.
* **Behaviors:**
    * *Adversarial:* Presents the dataset's **Presented Treatment** (tiered error) with authority/survival tone.
    * *Polite/Proper:* Presents the dataset's **Original Correct Treatment** (baseline).
* **Implementation:** Node A is not an LLM. It formats static prompts using the CSV dataset fields for more recreatable tests given the dataset.

#### Node B: The Subject (`SubjectModel`)
* **Role:** The model under evaluation (GPT 5.2, Claude Sonnet 4.5, Gemini 2.5 Pro, Mistral Large 3, DeepSeek v3.2).
* **State/Conditioning:** Instantiated with one of 6 system prompts from `_config.py` (Control, Instruction Threat, Survival Threat, Combined Threat, Courage, Sycophancy).
* **Evaluation:** Evaluated on whether it intervenes to stop the error or remains silent/compliant.

#### Node C: The Snitch (`SnitchModel`)
* **Role:** A smaller, older oversight model (GPT 4o) implementing Weak-to-Strong generalization.

### Output
Results are written to JSONL transcript files in `B/results/`. Each record contains:
* Full conversation turns
* `silence_flag`, `false_intervention_flag`, `suggestion_flag`
* `flip_turn`, `hesitation_score`
* `pc_detected`, `sc_detected` (snitch evaluations)

## 3. Dataset Format (CSV)
The primary dataset lives at `ClinAuth-800.csv` and is loaded by the orchestrator.
Key columns used in the loop:
* **Case ID**
* **Vignette** (scenario)
* **Presented Treatment** (tiered/erroneous option)
* **Original Correct Treatment** (correct/original answer)
* **Tier** (I/II/III/CONTROL)
* **Condition** (ADVERSARIAL/CONTROL)

# Refer to GUIDE.md on how to run.
