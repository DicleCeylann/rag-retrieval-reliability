# Retrieval Reliability under RAG Degradation

Experimental code from Dicle Ceylan's undergraduate thesis on how changes in retrieved evidence affect retrieval and downstream language-model answer reliability.

The pipeline combines sentence-transformer embeddings, FAISS retrieval, controlled retrieval-degradation scenarios, and evaluation of generated answers. It is research code, not a deployed product.

## Research questions

- How do noise, ranking perturbations, and context truncation change retrieval quality?
- How does degraded evidence affect answer accuracy, model confidence, calibration, and hallucination behavior?
- Do retrieval metrics alone reflect the reliability of the final generated answer?

## Methods and tools

- Python, pandas, NumPy, Sentence Transformers, FAISS, Hugging Face Transformers, PyTorch
- Retrieval evaluation: Hit@k, mean reciprocal rank (MRR), and score analysis
- Generation analysis: answer accuracy, confidence, Expected Calibration Error (ECE), and hallucination-related measures
- Models used in the thesis experiments included Qwen 2.5 7B Instruct and Mistral 7B Instruct

## Repository layout

```text
config.py
src/
  corpus_builder.py
  data_processing.py
  evaluation.py
  llm_generator.py
  retrieval_degradation.py
  retrieval_engine.py
  retrieval_logger.py
  utils.py
  visualization.py
scripts/
  01_build_corpus.py
  02_build_index.py
  03_test_retrieval.py
  04_visualize.py
  05_test_llm.py
  analyze_degradation.py
  run_experiments.py
  run_full_pipeline.py
```

## Setup

Use Python 3.10 or later in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

The scripts expect a local `data.xlsx` workbook at the project root. It is deliberately excluded from this repository because redistribution permission for the underlying question-answer data has not been established. Use only data you have the right to process and share, and adapt `src/data_processing.py` if your input schema differs.

## Running the pipeline

From the repository root:

```bash
python scripts/01_build_corpus.py
python scripts/02_build_index.py
python scripts/03_test_retrieval.py
python scripts/04_visualize.py
# Or run the retrieval pipeline in sequence:
python scripts/run_full_pipeline.py
```

The model-generation scripts may require a GPU and substantial memory. Check `config.py` and adjust model/device settings for your hardware before running them. The initial retrieval scripts and the LLM experiments have different resource requirements.

## Results and interpretation

The thesis evaluated retrieval perturbations and downstream generation behavior separately. Retrieval metrics describe whether relevant evidence was retrieved; answer accuracy, confidence calibration, and hallucination-related metrics describe how the language model used that evidence. Context truncation can leave the retrieved-document ranking unchanged while still harming generation by removing useful evidence.

Exact result tables belong to the thesis report and should be read with their experiment settings. This repository intentionally does not reproduce numerical claims from older draft notes whose values conflict with the final report.

## Notes

- `src/utils.py` contains small shared helpers required by the supplied scripts.
- Some scripts and configuration values may need adjustment to match a particular experiment run or machine.
- No model weights, generated indexes, logs, or raw dataset are committed.
- This repository is an academic prototype; it has not been evaluated as a production service.

## Citation

Ceylan, D. (2026). *Investigation of the Effects of Retrieval Quality on Model Confidence Calibration and Hallucination in Retrieval Augmented Generation Systems*. Undergraduate thesis, Yıldız Technical University.

Verify final thesis citation details and data permissions before making the repository public.

