# Changelog

## 2.0.0

Rewrite of the two Colab notebooks (`Model-Training.ipynb`, `Dashboard.ipynb`)
into a uv-managed Python package with a CLI, tests and CI. The notebooks are
removed; they remain in git history.

### Fixed

- **No-context inputs were scored in a format the model never saw.** Training
  encoded every row as a (context, response) pair, so rows without context
  became `<s></s></s>text</s>`; the dashboard sent `<s>text</s>`, and LIME sent a
  third format (`context </s> response` as one string). All paths now share one
  encoder (`sarcasm.text.encode`), and the model's format is recorded in
  `training_meta.json` (`input_format`). On the deployed model this moves, for
  example, "I absolutely love Mondays. Best day of the week." from 67% to 96%
  sarcastic, and a sincere headline from 51% to 12%.
- HTML injection: user text was inserted into the result card unescaped.
- Prediction history was a global list shared by every visitor of the Space;
  CSV export went to one fixed `/tmp` path. History is now per session and
  exports use unique temporary files.
- Reported metrics came from the validation split also used for checkpoint
  selection. Training now holds out a test split; TweetEval's official test
  split is no longer trained on.
- `CUDA_LAUNCH_BLOCKING=1` (a debugging switch that slows training) was left on.
- Every sequence was padded to the longest in the dataset; now padded per batch,
  with length-grouped batches.
- The trained model was loaded with `ignore_mismatched_sizes=True`, which would
  silently re-initialise the classifier head on a mismatch.
- No label names in the model config (`pipeline` returned `LABEL_0`/`LABEL_1`),
  no model card on the Hub, and the README's pipeline example passed a literal
  `</s></s>` string instead of a text pair.
- Reddit SARC used the first 90k rows of the file instead of a random sample;
  duplicate and contradictory rows were not removed.
- The README described files that did not exist and training features that were
  not implemented (frozen embeddings, selection by validation loss).
- The dashboard ran `pip install` at start-up; dependencies were unpinned.

### Added

- Three more datasets: FigLang 2020 (with conversation context), iSarcasmEval
  2022 and EPIC irony.
- Temperature scaling and an F1-tuned decision threshold, fit on validation.
- Test report per source, ROC-AUC, confusion matrix and calibration (ECE,
  reliability bins) in `training_meta.json`, the model card and the dashboard.
- `SarcasmDetector` library: batching, conversation threads, fast occlusion
  and LIME explanations, result caching, optional int8 quantization.
- `sarcasm` CLI: `train`, `predict`, `thread`, `batch`, `evaluate`, `serve`,
  `hub refresh-card`, `hub deploy-space`, `hub push`, with short aliases
  (`p`, `ui`, `eval`, `hub card`, `hub deploy`); `sarcasm train <name>` picks
  `configs/<name>.yaml`.
- Kaggle training in one cell (`scripts/kaggle.sh`): reads `HF_TOKEN` from
  Kaggle secrets and Reddit SARC from an attached `danofer/sarcasm` input.
- Colab notebook (`scripts/colab.ipynb`) for the free T4: writes to Drive,
  checkpoints every `eval_steps` and resumes with `sarcasm train --resume`
  after a dropped session.
- `sarcasm train -s key=value` overrides any config key; `data.upsample`
  repeats small sources in the training split only.
- Dashboard: thread tab, CSV upload and download in batch, threshold slider,
  explanation shown after the verdict, model tab built from metadata, API tab,
  public `/score` and `/score_thread` endpoints.
- YAML configs for `roberta-base` (default, upgrades the deployed model),
  `deberta-v3-base`, `roberta-large`, `deberta-v3-large` and a one-minute CPU
  smoke run.
- Generated model card; `hub refresh-card` upgrades the already-deployed v1
  model repo without retraining.
- Tests (pytest, tiny model), ruff and GitHub Actions CI.
