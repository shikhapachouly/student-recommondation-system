# Phased Pipeline

Run each phase from the **project root** directory, e.g.:

```bash
cd C:\repos-personal\shikhapachouly\student-recommondation
python phases/phase1_preprocess.py
```

---

## Phases

| Phase | Script | What it does | Expected time |
|-------|--------|--------------|---------------|
| 1 | `phase1_preprocess.py` | Load → clean → engineer features → create targets → encode → save `X.npy` | < 1 min |
| 2 | `phase2_baselines.py` | Train LR, RF, SVM, XGBoost (5-fold CV) | 5–15 min |
| 3 | `phase3_dl_models.py` | Train TabNet, FT-Transformer, SAINT | 30–120 min |
| 4 | `phase4_shap.py` | Global SHAP analysis for all models | 10–30 min |
| 5 | `phase5_recommend_visualize.py` | Recommendation reports + result plots | 5–10 min |
| 6 | `phase6_paper.py` | Compile paper-ready tables and figures | < 2 min |

---

## Dependency chain

```
Phase 1  →  Phase 2  ──┐
         →  Phase 3  ──┤
         →  Phase 4  ──┤→  Phase 5  →  Phase 6
                        │
         (Phase 4 is independent of 2 & 3 — it retrains internally)
```

**Phase 1 is the only hard prerequisite for all subsequent phases.**

---

## Selective re-runs

### Re-run only one DL model
```bash
python phases/phase3_dl_models.py --model tabnet
python phases/phase3_dl_models.py --model ft_transformer
python phases/phase3_dl_models.py --model saint
```

### Re-run recommendations without re-running visualizations
```bash
python phases/phase5_recommend_visualize.py --skip-viz
```

### Re-run visualizations without re-running recommendations
```bash
python phases/phase5_recommend_visualize.py --skip-recs
```

---

## Leakage verification (Phase 1)

Phase 1 includes an assertion that **none of the target-defining columns
survive into the feature matrix**. If the assertion fails, the script will
exit with a clear error message before any model training begins.

Target columns excluded from all models:
- `current_cgpa` — defines `cgpa_category` and contributes to `at_risk`
- `backlog_status` — contributes to `at_risk`
- `internship_completion` — defines `career_ready`
- `academic_projects_completed_yn` — defines `career_ready`
- `internship_payment_status` — proxy for `career_ready`
- `placement_status` — outcome variable, not predicted
- `higher_education_interest_yn` — outcome variable, not predicted

Engineered features are also leakage-free:
- `academic_index` — uses only `tenth_percentage` and `twelth_percentage`
- `engagement_score` — uses only `extracurricular_support`, `workshop_seminar_participation_yn`, `community_service_yn`
