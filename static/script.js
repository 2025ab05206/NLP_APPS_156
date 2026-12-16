// Frontend logic: sends the text to Flask (POST /correct) and shows the results

const API_URL = "correct";          // relative -> works on localhost and behind a proxy
const MAX_CHARS = 5000;

const inputBox = document.getElementById("input-text");
const checkBtn = document.getElementById("check-btn");
const clearBtn = document.getElementById("clear-btn");
const sampleBtn = document.getElementById("sample-btn");
const modeSelect = document.getElementById("mode");
const message = document.getElementById("message");
const charCount = document.getElementById("char-count");
const outputSection = document.getElementById("output-section");

const SAMPLE = "She go to college every day. They was playing cricket. I am interested on NLP. " +
    "He bought an university book. I have seen him yesterday. " +
    "The results of the experiment is significant. The students completed their assignments.";


// ---------- helpers ----------
function escapeHtml(str) {
    return String(str)
        .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

function showMessage(text, type) {
    message.textContent = text;
    message.className = "message " + type;
}

function hideMessage() {
    message.className = "message hidden";
}

// Wrap the error spans of one sentence in <span class=...>
// spanKey = "orig_span" or "corr_span"
function highlight(sentence, errors, spanKey, cssClass) {
    const spans = errors
        .map(e => ({ start: e[spanKey][0], end: e[spanKey][1] }))
        .sort((a, b) => a.start - b.start);

    let html = "";
    let pos = 0;
    for (const s of spans) {
        if (s.start < pos) continue;            // overlapping, skip
        html += escapeHtml(sentence.slice(pos, s.start));
        if (s.start === s.end) {
            // nothing on this side (e.g. a missing / deleted word) -> small marker
            html += `<span class="${cssClass} empty" title="word ${cssClass === "del" ? "missing" : "removed"} here">^</span>`;
        } else {
            html += `<span class="${cssClass}">${escapeHtml(sentence.slice(s.start, s.end))}</span>`;
        }
        pos = s.end;
    }
    html += escapeHtml(sentence.slice(pos));
    return html;
}


// ---------- rendering ----------
function renderSummary(summary) {
    const box = document.getElementById("summary");
    const stats = [
        [summary.sentences, "Sentences"],
        [summary.sentences_with_errors, "Sentences with errors"],
        [summary.total_errors, "Errors found"],
        [summary.mode, "Mode"],
        [summary.time_ms + " ms", "Processing time"],
        [summary.device, "Device"],
    ];
    box.innerHTML = stats.map(([n, l]) =>
        `<div class="stat"><div class="num">${escapeHtml(n)}</div><div class="lbl">${l}</div></div>`
    ).join("");
}

function renderSentence(r, index) {
    const card = document.createElement("div");
    card.className = "card sentence-card" + (r.has_error ? " has-error" : "");

    let badges;
    if (r.has_error) {
        badges = r.error_category.split(", ")
            .map(c => `<span class="badge cat">${escapeHtml(c)}</span>`).join("");
    } else {
        badges = `<span class="badge ok">No error - sentence kept unchanged</span>`;
    }

    let html = `
        <div class="sentence-head">
            <strong>Sentence ${index + 1}</strong>
            <div>${badges}<span class="badge src">source: ${escapeHtml(r.source)}</span></div>
        </div>
        <div class="row"><b>Original:</b> ${highlight(r.original, r.errors, "orig_span", "del")}</div>
        <div class="row"><b>Corrected:</b> ${highlight(r.corrected, r.errors, "corr_span", "ins")}</div>`;

    if (r.has_error) {
        const rows = r.errors.map(e => `
            <tr>
                <td>${e.incorrect ? escapeHtml(e.incorrect) : "<i>(missing)</i>"}</td>
                <td>${e.correction ? escapeHtml(e.correction) : "<i>(remove)</i>"}</td>
                <td>${escapeHtml(e.category)}<br><small>${escapeHtml(e.errant_type)}</small></td>
                <td>${escapeHtml(e.explanation)}</td>
            </tr>`).join("");
        html += `
            <table class="errors">
                <thead><tr><th>Identified error</th><th>Suggestion</th><th>Category</th><th>Explanation</th></tr></thead>
                <tbody>${rows}</tbody>
            </table>`;
    }
    card.innerHTML = html;
    return card;
}

function renderResults(data) {
    if (!data || !Array.isArray(data.results)) {
        throw new Error("Invalid response received from the server.");
    }
    renderSummary(data.summary || {});

    document.getElementById("full-original").innerHTML =
        data.results.map(r => highlight(r.original, r.errors, "orig_span", "del")).join(" ");
    document.getElementById("full-corrected").innerHTML =
        data.results.map(r => highlight(r.corrected, r.errors, "corr_span", "ins")).join(" ");

    const list = document.getElementById("results");
    list.innerHTML = "";
    data.results.forEach((r, i) => list.appendChild(renderSentence(r, i)));
    outputSection.classList.remove("hidden");

    const n = data.summary ? data.summary.sentences_with_errors : 0;
    showMessage(n === 0 ? "No grammatical errors found." :
        `Found errors in ${n} sentence(s). See the details below.`, "info");
}


// ---------- API call ----------
async function checkGrammar() {
    const text = inputBox.value.trim();
    if (text === "") {
        showMessage("Please enter some text before checking.", "error");
        outputSection.classList.add("hidden");
        return;
    }
    if (text.length > MAX_CHARS) {
        showMessage(`Text is too long (maximum ${MAX_CHARS} characters).`, "error");
        return;
    }

    hideMessage();
    checkBtn.disabled = true;
    checkBtn.innerHTML = '<span class="spinner"></span>Checking...';

    try {
        const response = await fetch(API_URL, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text: text, mode: modeSelect.value }),
        });

        let data;
        try {
            data = await response.json();
        } catch (e) {
            throw new Error("Server returned an invalid (non-JSON) response.");
        }
        if (!response.ok) {
            throw new Error(data.error || `Server error (HTTP ${response.status}).`);
        }
        renderResults(data);
    } catch (err) {
        outputSection.classList.add("hidden");
        if (err instanceof TypeError) {
            // fetch() throws TypeError when the server cannot be reached
            showMessage("Cannot connect to the Flask backend. Is the server running?", "error");
        } else {
            showMessage(err.message, "error");
        }
    } finally {
        checkBtn.disabled = false;
        checkBtn.textContent = "Check Grammar";
    }
}


// ---------- events ----------
checkBtn.addEventListener("click", checkGrammar);

clearBtn.addEventListener("click", () => {
    inputBox.value = "";
    inputBox.placeholder = "";
    charCount.textContent = `0 / ${MAX_CHARS} characters`;
    outputSection.classList.add("hidden");
    document.getElementById("results").innerHTML = "";
    hideMessage();
    inputBox.focus();
});

sampleBtn.addEventListener("click", () => {
    inputBox.value = SAMPLE;
    charCount.textContent = `${SAMPLE.length} / ${MAX_CHARS} characters`;
});

inputBox.addEventListener("input", () => {
    charCount.textContent = `${inputBox.value.length} / ${MAX_CHARS} characters`;
});

// Ctrl + Enter also submits
inputBox.addEventListener("keydown", e => {
    if (e.ctrlKey && e.key === "Enter") checkGrammar();
});
