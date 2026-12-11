# Corpus: ICMR Standard Treatment Workflows (STWs)

Source index: https://www.icmr.gov.in/standard-treatment-workflows-stws.

PDFs were downloaded with `scripts/download_stws.py` (raw anchors recorded in `data/source_urls.json`).

Budget-driven corpus: **10 single-condition STWs across 4 specialties** are used by the pipeline; the other 166 PDFs are parked in `data/raw_unused/` (not deleted, not used).

| # | Condition | Specialty | ICD (as printed) | Page(s) | Chunks | Source file | Source URL |
|---|---|---|---|---|---|---|---|
| 1 | Acute Kidney Injury (AKI) | Nephrology | ICD-11-GB60 | 1 | 15 | `acutekidneyinjury-updated.pdf` | https://www.icmr.gov.in/icmrobject/uploads/STWs/1784807239_acutekidneyinjury-updated.pdf |
| 2 | Chronic Kidney Disease (CKD) | Nephrology | ICD-11-GB61 | 1 | 24 | `chronickidneydisease-updated.pdf` | https://www.icmr.gov.in/icmrobject/uploads/STWs/1784807344_chronickidneydisease-updated.pdf |
| 3 | Approach to Hyponatremia | Nephrology | ICD-10-E87.1 | 1 | 3 | `approach_to_hyponatremia.pdf` | https://www.icmr.gov.in/icmrobject/uploads/STWs/1726567243_approach_to_hyponatremia.pdf |
| 4 | Asthma | Pulmonology | ICD-10-J45 | 1 | 15 | `pulmonology_asthma.pdf` | https://www.icmr.gov.in/icmrobject/uploads/STWs/1725952329_pulmonology_asthma.pdf |
| 5 | Chronic Obstructive Pulmonary Disease (COPD) | Pulmonology | ICD-10-J44.9 | 1 | 29 | `pulmonology_chronic_obstructive_pulmonary_disease.pdf` | https://www.icmr.gov.in/icmrobject/uploads/STWs/1725952329_pulmonology_chronic_obstructive_pulmonary_disease.pdf |
| 6 | Acute Respiratory Infections | Pulmonology | ICD-10-J09-J18 | 1 | 28 | `pulmonology_acute_respiratory_infections.pdf` | https://www.icmr.gov.in/icmrobject/uploads/STWs/1725963734_pulmonology_acute_respiratory_infections.pdf |
| 7 | Hypertension in Adults | Cardiology | ICD-11 BA00 | 1 | 20 | `hypertensioninadults_final.pdf` | https://www.icmr.gov.in/icmrobject/uploads/STWs/1778941063_hypertensioninadults_final.pdf |
| 8 | Tachyarrhythmia | Cardiology | ICD-10-P29.11 | 1 | 8 | `6_tachyarrhythmia.pdf` | https://www.icmr.gov.in/icmrobject/uploads/STWs/1726651144_6_tachyarrhythmia.pdf |
| 9 | Postpartum Haemorrhage (PPH) | Obstetrics | ICD-11-JA43 | 1 | 15 | `updatedpostpartumhaemorrhage.pdf` | https://www.icmr.gov.in/icmrobject/uploads/STWs/1768382528_updatedpostpartumhaemorrhage.pdf |
| 10 | Antenatal Management of Normal Pregnancy | Obstetrics | ICD-11-QA42 | 1 | 20 | `ante-natalmanagementofnormalpregnancy-7.pdf` | https://www.icmr.gov.in/icmrobject/uploads/STWs/1771568619_ante-natalmanagementofnormalpregnancy-7.pdf |

Every STW is a poster-style page with boxed sections; parsing keeps box order and
ALL-CAPS section headings (symptoms, investigations, treatment, referral, red flags, care level).
