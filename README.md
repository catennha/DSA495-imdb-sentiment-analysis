# IMDb Movie Review Sentiment Classification

**Author:** Christopher Tennhardt | DSA495

## Purpose
Given an IMDb movie review, classify its sentiment as positive or negative. Compare a majority baseline, TF-IDF logistic regression and an existing SST-2-fine-tuned DistilBERT classifier. The goal is useful aggregate audience-feedback analysis, not definitive judgments about individuals.

## Project map
Start with [the executed notebook](notebooks/DSA495_IMDb_Sentiment_Analysis.ipynb).

| Path | Purpose |
|---|---|
| `notebooks/` | Complete workflow and saved execution evidence |
| `results/` | Saved charts, validation scores, rounded metrics and qualitative annotations |
| `poster/` | Editable poster and PNG from Component 2 |
| `requirements.txt` | Observed core dependency versions and additional dependencies |
| `.gitignore` | Excludes local data, caches and regenerated outputs |

## Reproduce the analysis
1. Clone this repository: `git clone https://github.com/catennha/DSA495-imdb-sentiment-analysis.git`.
2. Open the notebook in Google Colab (upload it or use File > Open notebook > GitHub). Select a GPU runtime if available.
3. Run all cells in order. The installation cell installs the recorded core package versions; Colab supplies PyTorch and scientific packages. Restart the runtime if requested and rerun.
4. The notebook downloads the dataset and model automatically; internet access is required. No API key is normally needed for these public resources.
5. Inspect the printed versions, split counts, validation scores, metrics, confusion matrices and bootstrap interval. Figures and CSVs are generated in `poster_outputs/` relative to the working directory.
6. To inspect selected full reviews locally, uncomment the optional display line in the error-analysis cell. Clear raw review outputs before sharing the notebook.

For local execution, create a virtual environment using a compatible Python version, activate it, run `python -m pip install -r requirements.txt`, then `jupyter notebook`. Open the notebook and skip its Colab installation cell if dependencies are already installed. CPU inference is supported but slower. Install a compatible PyTorch build for your platform if the listed build is unavailable.

## Environment
Recorded run: Python 3.13.16, scikit-learn 1.6.1, datasets 4.8.5, transformers 5.22.1, PyTorch 2.14.1+cu130, GPU available. Other package versions were not recorded and are left unpinned. Seed 42 controls sampling and model randomness. Exact hardware, dependency resolution and upstream dataset/model revisions may affect reproduction; this is not a complete environment lockfile.

## Data access and preparation
- [Hugging Face IMDb](https://huggingface.co/datasets/stanfordnlp/imdb), originally the [Stanford Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/).
- 50,000 labeled reviews (25,000 train, 25,000 test); exclude the unlabeled split. Labels: 0 negative, 1 positive. Each row is a review.
- Decode HTML, remove line-break tags, normalize whitespace, retain negation and punctuation. Remove exact normalized duplicates and conflicting labels; exclude 123 test texts overlapping training.
- Stratified development split: 19,921 fit, 4,981 validation. Fixed stratified held-out sample: 2,000 (994 negative, 1,006 positive). Assertions check no exact normalized overlap between fit/validation and held-out text.
- Review text is obtained from the source rather than committed as raw data. Check source terms before redistribution.

## Models
1. Majority-class baseline.
2. TF-IDF unigrams/bigrams, up to 50,000 features, minimum document frequency 3, sublinear term frequency; logistic regression. Compare C=0.5 and C=2 using validation macro F1; select C=2 and refit on 24,902 development reviews.
3. [DistilBERT SST-2 classifier](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english), no local fine-tuning; 512-token limit.

## Results
All models evaluated on the same held-out sample.

| Model | Accuracy | Macro F1 | Inference seconds |
|---|---:|---:|---:|
| Majority baseline | 50.30% | 0.3347 | 0.0004 |
| TF-IDF + LR | 90.25% | 0.9025 | 0.6454 |
| DistilBERT | 89.15% | 0.8915 | 31.3841 |

![Model comparison](results/model_comparison.png)

LR improved accuracy over baseline by 39.95 percentage points and was about 49 times faster than DistilBERT in this run. The paired bootstrap 95% interval for DistilBERT minus LR accuracy was −2.65 to +0.50 percentage points; it includes zero, so the accuracy difference is not conclusive. Timing depends on hardware and batching.

![LR confusion matrix](results/confusion_TF-IDF_plus_LR.png)

![DistilBERT confusion matrix](results/confusion_DistilBERT.png)

## Error analysis and limitations
Models disagreed on 12.5% of reviews. 258 reviews (12.9%) exceeded 512 tokens; DistilBERT accuracy was 84.50% in this subgroup versus 89.84% on shorter reviews. This association does not establish causation.

![Performance by input length](results/length_performance.png)

The [12 qualitative annotations](results/error_annotations.csv) include mixed sentiment, ambiguous labels, indirect criticism and sarcasm. They are selected examples, not population-level error frequencies. Binary labels omit neutral and mixed opinions; exact deduplication cannot rule out near duplicates or overlap with pretrained data. Confidence scores are not calibrated. Future work could fine-tune on IMDb and evaluate the full test partition.

## AI-use statement
Gemini in Google Colab was used for suggestions, troubleshooting and notebook organization. The analysis was executed in Colab and saved results were used to assemble this repository.

## Saved evidence
The results CSVs reproduce the displayed rounded values from the executed notebook, not a new model run. Figures are extracted from its saved outputs. The notebook has been edited to suppress raw review displays and document dependencies; the revised version has not been rerun end to end.
