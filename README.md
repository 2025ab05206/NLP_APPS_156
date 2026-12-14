# Grammar Error Detection and Correction (GED/GEC) Web Application

Flask backend + HTML/CSS/JavaScript frontend + hybrid NLP engine
(pretrained T5 grammar model + spaCy rule based checker + over-correction gate,
ERRANT for error classification).

## Team and contributions

| Member | Student ID | Module owned | Report sections | Screenshots | Contribution |
|---|---|---|---|---|---|
| ASWATHY H | 2025AB05203 | Dataset and preprocessing (`data/prepare_dataset.py`, `gec_engine/preprocess.py`) | Section 2 (Task 1) | 03, 06 | 25% |
| SANGANAMONI DINESH | 2025AA05767 | Evaluation (`evaluate.py`, `data/test_sentences.csv`), lab evaluation runs | Sections 8, 9; Q5 (Task 4) | 05, 09 | 25% |
| SRINEVEDA R S | 2025AB05206 | Flask API and frontend (`app.py`, `templates/`, `static/`) | Sections 5, 6, 7; Q1, Q2 (Task 3) | 01, 07, 08 | 25% |
| SANJEEVI MURALI | 2025AB05075 | NLP engine (`t5_model.py`, `rules.py`, `classifier.py`, `checker.py`) | Sections 3, 4; Q3, Q4 (Task 2) | 02, 04 | 25% |

## Folder structure

```
GEC_App/
├── app.py                    Flask server (POST /correct, GET /health, GET /)
├── evaluate.py               Task 4: evaluation, comparison, failure cases, plots
├── run_on_prayogshala.ipynb  notebook to run everything on the BITS Prayogshala GPU
├── requirements.txt
├── gec_engine/
│   ├── preprocess.py         cleaning, validation, sentence splitting
│   ├── t5_model.py           T5 model wrapper (generation + log-prob scoring)
│   ├── rules.py              rule based checker (spaCy dependency parse)
│   ├── classifier.py         ERRANT based error detection / classification / explanation
│   └── checker.py            full pipeline + over-correction gate
├── templates/index.html      frontend page
├── static/style.css
├── static/script.js          fetch() calls to the Flask API
├── data/
│   ├── prepare_dataset.py    Task 1: downloads + preprocesses CoNLL-2014
│   └── test_sentences.csv    45 unseen test sentences (10 correct controls)
├── results/                  created by evaluate.py
└── screenshots/              application screenshots (see screenshots/README.md)
```

## 1. Installation

Python 3.9 - 3.12 is recommended.

```bash
python -m venv venv
# Windows: venv\Scripts\activate      Linux: source venv/bin/activate

# PyTorch with CUDA (pick the CUDA version that matches the GPU driver, check with nvidia-smi)
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Check that the GPU is visible:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The code automatically uses `cuda` when available, otherwise CPU.
The T5 model (~900 MB) is downloaded from Hugging Face on the first run.

## 2. Prepare the dataset (Task 1)

```bash
python data/prepare_dataset.py
```

Downloads the CoNLL-2014 test data (linked from github.com/chrisjbryant/doc-gec),
parses the M2 file and writes `data/conll14_test.jsonl`, `data/dataset_stats.csv`
and `data/category_examples.csv`.

## 3. Run the web application

```bash
python app.py              # http://localhost:5000
python app.py --port 8000
python app.py --no-model   # rule based only (no GPU / no download needed)
```

Open http://localhost:5000 in the browser, type text, press **Check Grammar**.

API test from the command line:

```bash
curl -X POST http://localhost:5000/correct -H "Content-Type: application/json" \
     -d "{\"text\": \"She go to college every day. They was playing cricket.\"}"
```

Request fields: `text` (required), `mode` = `hybrid` (default) | `t5` | `rule`.

## 4. Run the evaluation (Task 4)

```bash
python evaluate.py               # full run (CoNLL-2014: 1312 sentences)
python evaluate.py --conll_n 300 # quick run
```

Outputs in `results/`: metrics tables (csv), predictions, failure cases,
`comparison.png` and `margin_sweep.png`.

## 5. Running on BITS Prayogshala (GPU lab)

1. Upload the `GEC_App` folder (zip it, upload, then `unzip GEC_App.zip` in a terminal).
2. Open `run_on_prayogshala.ipynb` and run the cells in order. The notebook installs
   the packages, checks the GPU, prepares the dataset, runs the evaluation and starts the
   Flask server in the background and tests the `/correct` API.
3. To open the web page: if the lab has the Jupyter server proxy, the app is at
   `<your-jupyter-url>/proxy/5000/` (all paths in the frontend are relative so it works
   behind the proxy). Otherwise run `python app.py` on your own machine for the UI
   screenshots and use Prayogshala for the GPU evaluation.

If the lab has no internet access, download the model on a machine that has it
(`vennify/t5-base-grammar-correction`), upload the folder, and set
`MODEL_NAME` in `gec_engine/t5_model.py` to the local folder path.

## Notes

- The T5 model is used **only for inference** (pretrained by its authors on JFLEG).
  No training or fine-tuning is done in this project. The only "tuning" is choosing the
  over-correction gate margin on the CoNLL-2014 dev split (first 400 sentences).
