# Run ResumeAI live on your own computer

The public demo (https://chakri-resumeai.streamlit.app/) shows hand-written sample results
and never calls an AI. To analyse **your own** resume with Claude, run ResumeAI on your own
computer with your own Anthropic API key. It takes about 15 minutes. You pay Anthropic
directly for what you use, usually a few cents per resume.

## What you need

- A computer with macOS, Windows or Linux
- **Python 3.12** (https://www.python.org/downloads/)
- **Git** (https://git-scm.com/downloads), or download the code as a ZIP from GitHub
- An **Anthropic API account** with a little prepaid credit (step 1)

## 1. Get an Anthropic API key

A Claude.ai subscription (Pro or Max) is separate and does **not** include API credit.

1. Sign up at **https://platform.claude.com** (the Claude Console).
2. Open **Billing**, add a payment method and buy a small amount of prepaid credit.
3. Recommended: set a **monthly spend limit** in the Console. This is your real safety cap.
4. Open **API Keys** → **Create Key**. Copy the key; it is shown only once.

Treat the key like a password. Never share it, post it, or put it in a public website.

## 2. Download and install ResumeAI

macOS / Linux:

```bash
git clone https://github.com/Chakri104/ResumeAI.git
cd ResumeAI
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
git clone https://github.com/Chakri104/ResumeAI.git
cd ResumeAI
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 3. Add your key

Copy the example settings file:

- macOS / Linux: `cp .env.example .env`
- Windows: `copy .env.example .env`

Open `.env` in a text editor and change two lines:

```
RESUMEAI_MODE=live
ANTHROPIC_API_KEY=paste-your-key-here
```

Leave everything else as it is. `.env` stays on your computer. It is excluded from Git, so it is
never uploaded if you push the code somewhere.

## 4. Start it

```bash
streamlit run app.py
```

Your browser opens http://localhost:8501. The page should no longer say "Public demo"; it shows
"Private live mode" (or "Private workspace" in the header).
If it reports a configuration problem, check the two lines in `.env`.

To stop the app, press `Ctrl+C` in the terminal. To start it again later, open a terminal in
the `ResumeAI` folder, activate the environment (step 2) and run `streamlit run app.py`.

## 5. Use it

1. Paste your resume, or upload a text-based PDF. Review the extracted text.
2. Paste the job description.
3. **Analyse resume**: a job-fit estimate with quoted evidence.
4. **Generate tailored resume**: review the fact-check flags, edit, then approve.
5. **Generate cover letter** (needs an approved resume), review and approve.
6. Download the PDF or TXT.

Always read the output yourself. ResumeAI is instructed never to invent experience, and Python
checks flag claims they cannot trace back to your resume. These checks can still miss things
or raise false alarms, so the final responsibility is yours.

## What it costs

Each paid button shows its estimate before you click. Typical costs, from one measured run:

| Action | Requests | Typical |
|---|---:|---:|
| Analyse | 1 | ~$0.03 |
| Generate tailored resume | 2 | ~$0.04 |
| Generate cover letter | 1 | ~$0.02 |
| **Full workflow** | 4 | **~$0.09–0.13** |

A single action can cost several times more in the worst case, for example with long
documents or a retry. ResumeAI stops each browser session at an estimated **$1** (change it
with `RESUMEAI_SESSION_BUDGET_USD`, at most 5). These are estimates. Your Anthropic Console
shows the real bill, and its spend limit is the real cap.

## Privacy

- The app runs on your computer. Nothing is stored on a server, and nothing is saved to disk
  unless you download it.
- When you click a paid button, the **text** of your resume and the job description is sent to
  Anthropic to generate the result. The PDF file itself is never sent.
- Results live only in your browser tab and disappear when you close it.

## Troubleshooting

| Problem | Fix |
|---|---|
| Still shows "Public demo" | `RESUMEAI_MODE=live` is missing or misspelt in `.env`; restart the app. |
| "API not configured" or authentication error | Check the key in `.env` (no spaces or quotes); create a new key if needed. |
| Billing or credit error | Add credit in the Console under Billing. |
| "Session spending limit reached" | Open a new browser tab, or raise `RESUMEAI_SESSION_BUDGET_USD` (at most 5). |
| "Port 8501 is not available" | Another app is using it. Run `streamlit run app.py --server.port 8502`. |
| PDF text is empty or garbled | Scanned PDFs are not supported (no OCR). Paste the text instead. |
| `python3.12` not found | Install Python 3.12 and use that exact version. |

## Do not host live mode publicly

Live mode has no login, and its spending limit is per browser session. If you put your key
on a public website, anyone could use your credit. Keep live mode on your own computer.
