# Evaluation results

24 questions x 3 retrieval modes. Scores: correctness 0/0.5/1 (LLM judge, `qwen/qwen3.8-27b`), citation accuracy is exact gold doc+page match, refusal accuracy is whether the model refused exactly when the question is out of corpus (and did not refuse in-corpus questions).

| Mode | N | Correctness (mean) | Citation accuracy | Faithfulness | Refusal accuracy | Mean latency (s) | Mean context tokens |
|---|---|---|---|---|---|---|---|
| graph_only | 24 | 0.542 | 0.65 | 1.0 | 0.71 | 61.735 | 1214 |
| vector_only | 24 | 0.875 | 0.95 | 1.0 | 0.96 | 69.014 | 1239 |
| hybrid | 24 | 0.761 | 0.90 | 0.75 | 0.96 | 86.987 | 2067 |

## Correctness by question type (hybrid)

| Type | N | Mean correctness | Citation accuracy |
|---|---|---|---|
| factual_dose | 5 | 0.8 | 0.80 |
| investigation | 2 | 1.0 | 1.00 |
| multi_hop | 3 | 0.833 | 1.00 |
| referral_red_flag | 4 | 0.375 | 0.75 |
| refusal | 4 | 1.0 | nan |
| treatment_step | 6 | 0.7 | 1.00 |

## Failure cases (honest analysis)

### q04 (treatment_step, graph_only) — correctness 0.5, citation_hit 1
- Question: What are the preliminary actions in the management of acute kidney injury?
- Gold: Monitor urine volume and body weight; identify and treat complications; correct hydration status; stop nephrotoxic drugs; exclude urinary outflow obstruction; stabilize blood pressure; treat infection; assess dialysis need; optimize blood sugar level.
- Model: Preliminary actions include admission for stabilization and further evaluation, evaluation of volume status, detailed investigation for infections, looking for underlying chronic kidney disease, and assessing for any life‑threatening complications [ACUTE KIDNEY INJURY, p.1]. _This is decision support only and is not a substitute for clinical judgement; ICMR STWs are advisory and care must be individualised._
- Judge: The candidate answer is faithful to the provided context but omits several key preliminary actions listed in the gold answer (such as monitoring urine volume, correcting hydration, stopping nephrotoxic drugs, and excluding obstruction), resulting in a partial match.
- Analysis: content gap or partial match.

### q05 (treatment_step, graph_only) — correctness 0.0, citation_hit 1
- Question: How should atonic postpartum haemorrhage be managed pharmacologically?
- Gold: Any of the following options alone or in combination as per availability: Inj Methyl Ergometrine 0.2 mg IM or IV slowly (max 5 doses, 1mg), Tab Misoprostol (PGE1) 800 micrograms per rectal or sublingual, or Inj Carboprost (PGF2 alpha) 250 micrograms IM (max 8 doses, 2mg); Tranexamic Acid 1g slow IV as an adjunct within three hours of delivery.
- Model: Give Inj. Oxytocin 10 IU IM (if not given after delivery) and start an Oxytocin infusion of 20 IU in 500 ml RL/NS administered at 40‑60 drops per minute [POSTPARTUM HAEMORRHAGE, p.1]. _This is decision support only and is not a substitute for clinical judgement; ICMR STWs are advisory and care must be individualised._
- Judge: The candidate answer omits the specific second-line pharmacological agents (Methyl Ergometrine, Misoprostol, Carboprost, Tranexamic Acid) required by the gold answer for managing atonic PPH, providing only the initial oxytocin step.
- Analysis: content gap or partial match.

### q06 (factual_dose, graph_only) — correctness 0.5, citation_hit 1
- Question: What is the oxytocin regimen for postpartum haemorrhage after delivery?
- Gold: Inj. Oxytocin 10 IU IM if not given after delivery; start oxytocin infusion 20 IU in 500 ml RL/NS at 40-60 drops per minute; an IV bolus of oxytocin should NOT be given.
- Model: Give Inj. Oxytocin 10 IU IM (if not given after delivery) and start an Oxytocin infusion of 20 IU in 500 ml RL/NS at 40‑60 drops per minute [POSTPARTUM HAEMORRHAGE, p.1] _This is decision support only and is not a substitute for clinical judgement; ICMR STWs are advisory and care must be individualised._
- Judge: The candidate correctly identifies the IM dose and infusion regimen supported by the context but omits the specific clinical warning that an IV bolus should not be given, which is a key part of the gold answer.
- Analysis: content gap or partial match.

### q07 (treatment_step, graph_only) — correctness 0.0, citation_hit 0
- Question: What is the stepwise antihypertensive protocol (protocol 1) suggested for adults with high blood pressure?
- Gold: Prescribe Amlodipine 5mg; after 4 weeks if still high add Telmisartan 40mg; then increase Telmisartan to 80mg; then increase Amlodipine to 10mg; then add Chlorthalidone 12.5mg, reassessing BP after each 4 weeks.
- Model: Not covered in the provided ICMR STWs. _This is decision support only and is not a substitute for clinical judgement; ICMR STWs are advisory and care must be individualised._
- Judge: The provided context does not contain the specific stepwise pharmacological protocol (Protocol 1) with drug names and doses, so the candidate's refusal is faithful to the context, but it fails to provide the answer required by the gold standard.
- Analysis: refused an in-corpus question (over-refusal).

### q09 (referral_red_flag, graph_only) — correctness 0.5, citation_hit 1
- Question: When is a hypertensive patient with very high blood pressure referred to emergency care?
- Gold: Systolic BP at or above 180 and/or diastolic at or above 120 mmHg WITH symptoms of target-organ damage (visual disturbance, dizziness, confusion, headache, chest pain, breathlessness, sudden weakness or speech difficulty); stabilise ABC and refer to emergency care at a higher centre.
- Model: When there is suspected damage (e.g., organ injury) due to very high blood pressure, the patient should be stabilised (ABC) and referred to emergency care at a higher centre. _This is decision support only and is not a substitute for clinical judgement; ICMR STWs are advisory and care must be individualised._
- Judge: The candidate correctly identifies the need to stabilize ABC and refer to emergency care when damage is suspected, which is supported by the context, but it omits the specific blood pressure thresholds (SBP >= 180 or DBP >= 120) and specific symptoms listed in the gold answer.
- Analysis: content gap or partial match.


## Token usage by stage (this run)

| Stage | Calls | Prompt tokens | Completion tokens | Cache hits |
|---|---|---|---|---|
| link | 37 | 8213 | 3645 | 25 |
| answer | 78 | 102073 | 13689 | 9 |
| judge | 55 | 62911 | 3266 | 3 |
