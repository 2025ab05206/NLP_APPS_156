# Screenshot guide

Nine screenshots of the application, taken on the **lab machine**. Each member takes the
screenshots assigned to them, saves them with the exact file name below and uploads them
to this folder from their own GitHub account.

| File name | Taken by |
|---|---|
| `01_interface.png` | Srineveda R S |
| `02_sva_correction.png` | Sanjeevi Murali |
| `03_prep_article.png` | Aswathy H |
| `04_context_tense.png` | Sanjeevi Murali |
| `05_correct_unchanged.png` | Sanganamoni Dinesh |
| `06_empty_input.png` | Aswathy H |
| `07_backend_error.png` | Srineveda R S |
| `08_api_curl.png` | Srineveda R S |
| `09_evaluation.png` | Sanganamoni Dinesh |

---

## Part A - Set up and start the app (each member, once)

Open a terminal on the lab machine.

**First time only** (if you do not have the project yet):

```bash
cd ~
git clone https://github.com/learnspacedinesh-wq/NLP_APPS_156.git
cd NLP_APPS_156
python -m venv venv
source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

**Every time** (if the project is already there):

```bash
cd ~/NLP_APPS_156          # or ~/Downloads/NLP_APPS_156, wherever you cloned it
git pull
source venv/bin/activate
python app.py
```

Wait until the terminal shows `Running on http://127.0.0.1:5000`. The first start takes
a minute (the T5 model is loaded). **Keep this terminal open** - closing it stops the app.

## Part B - Open the page in a browser

Use the first option that works:

| Option | Where the browser is | Address to open |
|---|---|---|
| A | Browser on the lab machine desktop | `http://localhost:5000` |
| B | Browser on your laptop (lab network / VPN) | `http://<lab-machine-IP>:5000` - the IP is printed by `python app.py`, e.g. `http://10.3.19.26:5000` |
| C | Browser on your laptop through an SSH tunnel | First run on your laptop: `ssh -L 5000:localhost:5000 <your-lab-user>@<lab-login-address>` (keep it open), then open `http://localhost:5000` |

## Part C - How to capture a screenshot

| You are on | Shortcut | Where the file goes |
|---|---|---|
| Linux lab desktop (option A) | `Shift + PrtSc` (select an area) or `PrtSc` (whole screen); or run `gnome-screenshot -a` in a terminal | `~/Pictures/` or `~/Pictures/Screenshots/` |
| Windows laptop (options B, C) | `Win + Shift + S`, select the area, then click the notification and **Save** | Where you choose (or `Pictures\Screenshots`) |

Rules for every screenshot:

- Make the browser window large enough to show the **whole result** (zoom out with `Ctrl + -` if needed).
- Include the **summary bar** (it shows *Device: CPU*, which proves it ran on the lab machine).
- Save as **PNG** with the **exact file name** from the table above.

## Part D - The nine screenshots, step by step

Before each one, click **Clear** so earlier results are not shown. Leave the mode
selector on **Hybrid** (default).

### 01_interface.png - Srineveda R S
1. Open the page (Part B). Do not type anything.
2. Capture the whole page: title, text box, mode selector and the three buttons.

### 02_sva_correction.png - Sanjeevi Murali
1. Type: `She go to college every day. They was playing cricket.`
2. Click **Check Grammar** and wait for the results.
3. Scroll so that the summary bar, the *Full text* boxes and both sentence cards are visible
   (red = wrong word, green = correction, category badge, explanation table).
4. Capture. If it does not fit on one screen, zoom out (`Ctrl + -`).

### 03_prep_article.png - Aswathy H
1. Type: `I am interested on NLP. He bought an university book.`
2. Click **Check Grammar**.
3. Capture both sentence cards (*Preposition* and *Article / determiner* categories),
   showing that the paragraph was split into two sentences.

### 04_context_tense.png - Sanjeevi Murali
1. Type: `I have seen him yesterday. She has lived in Chennai for ten years.`
2. Click **Check Grammar**.
3. Capture both cards: sentence 1 corrected to *I saw him yesterday* (Verb tense and aspect),
   sentence 2 with the green badge *No error - sentence kept unchanged*.

### 05_correct_unchanged.png - Sanganamoni Dinesh
1. Type: `The students completed their assignments.`
2. Click **Check Grammar**.
3. Capture the message *No grammatical errors found*, the summary bar (0 errors) and the
   green *No error - sentence kept unchanged* badge.

### 06_empty_input.png - Aswathy H
1. Click **Clear** so the text box is empty.
2. Click **Check Grammar**.
3. Capture the red message *Please enter some text before checking.*

### 07_backend_error.png - Srineveda R S
1. Type any sentence, e.g. `She go to college.`
2. Go to the terminal running `python app.py` and press `Ctrl + C` (the server stops).
3. Go back to the browser (do **not** reload the page) and click **Check Grammar**.
4. Capture the red message *Cannot connect to the Flask backend. Is the server running?*
   If possible, capture the stopped terminal next to it.
5. Start the server again with `python app.py` (needed for the next screenshot).

### 08_api_curl.png - Srineveda R S
1. With the server running, open a **second terminal** on the lab machine.
2. Run:
   ```bash
   curl -X POST http://localhost:5000/correct -H "Content-Type: application/json" \
        -d '{"text": "She go to college every day."}'
   ```
3. Capture the terminal showing the command and the JSON response
   (`"original"`, `"corrected"`, `"error_category"`, `"errors"`, `"summary"`).

### 09_evaluation.png - Sanganamoni Dinesh
1. Stop the app if it is running (`Ctrl + C`), or use a second terminal.
2. Run:
   ```bash
   cd ~/NLP_APPS_156 && source venv/bin/activate
   python evaluate.py
   ```
   (takes about 5-10 minutes on CPU)
3. When it finishes, scroll so the final tables are visible (test set and CoNLL-2014
   metrics: precision, recall, F0.5, GLEU) and capture the terminal.
4. Do **not** commit the new `results/` files from this run - the results already in the
   repository are the ones used in the report.

## Part E - Upload to GitHub (from your own account)

**Option 1 - website (easiest):**

1. Copy your PNG files to the computer where you use the browser (see below if they are on the lab machine).
2. Open https://github.com/learnspacedinesh-wq/NLP_APPS_156/tree/main/screenshots
3. Click **Add file -> Upload files**, drag in your PNGs, then click **Commit changes**.

**Option 2 - from the lab terminal:**

```bash
cd ~/NLP_APPS_156
git pull
cp ~/Pictures/Screenshots/0*.png screenshots/      # adjust the path to where you saved them
git add screenshots/*.png
git commit -m "Add screenshots <your name>"
git push            # password = your GitHub Personal Access Token
```

**Copying files from the lab machine to your laptop** (only needed for Option 1 with option A screenshots):

```
scp "<your-lab-user>@<lab-login-address>:~/Pictures/Screenshots/0*.png" .
```

(or use the lab's file browser / JupyterLab *Download*).

Check: all nine files should be listed in this folder, with the exact names above.
