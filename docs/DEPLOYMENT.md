# Publishing and deployment guide

Nothing in this guide has been run yet. Each step needs the owner's approval.

## 1. Local verification (free)

```bash
source .venv/bin/activate
pip install -r requirements-dev.txt
pip check                                   # dependency consistency
pip-audit -r requirements.txt               # known vulnerabilities (needs network)
python -m pytest -q                         # 765 passed + 6 xfail, mocked, no network
python -m evaluations.runner                # offline evaluation, exit code 0 = all passed
streamlit run app.py                        # public demo (RESUMEAI_MODE unset)
RESUMEAI_MODE=live streamlit run app.py     # private live mode (uses your .env key; paid on click)
```

Browser checks (done 2026-12-07, scripted in Chrome; 35/35 passed): demo banner, no upload,
read-only inputs, disabled live buttons, licence footer and source link; the full demo
workflow with edits, fact checks, approval and PDF/TXT downloads; light and dark themes;
a 390 px window; keyboard-only navigation. Repeat them by hand on the deployed app. Not yet
done: screen-reader testing.

## 2. Git and GitHub

The repository has no commits and no remote, and everything is untracked. `.gitignore`
excludes `.env`, `.claude/`, `.agents/`, `.venv/`, `outputs/`, caches, logs and PDFs other
than examples. Verified with `git add --dry-run .`.

**Repository description** (GitHub "About"):

> AI resume matcher and builder with evidence checks: Claude Sonnet 5.5 structured outputs,
> deterministic fact checking, human approval, offline demo. Python, Streamlit. AGPL-3.0.

Suggested topics: `python`, `streamlit`, `llm`, `claude`, `anthropic`, `pydantic`,
`structured-outputs`, `resume`, `ai-engineering`, `evaluation`.

**Step 0: set the source-code link** (AGPL section 13). Edit one line in `app_mode.py`:
`DEFAULT_SOURCE_URL = "https://github.com/Chakri104/ResumeAI"`. Then run
`python -m pytest -q`. The footer on every page then links to the repository, with no
hosting configuration needed.

Commit plan (grouped by area; ignore rules first so nothing private is ever staged):

```bash
cd resume-ai
# Commits record a name and email publicly. Git has none configured for this repository yet;
# GitHub's private noreply address (Settings -> Emails) avoids publishing your real email.
git config user.name  "<name to show publicly>"
git config user.email "<id>+<username>@users.noreply.github.com"

git symbolic-ref HEAD refs/heads/main        # name the first branch "main" (currently "master", no commits)
git status --short                           # review: no .env, .claude, outputs, .venv

git add LICENSE NOTICE THIRD_PARTY_NOTICES.md
git commit -m "Add AGPL-3.0-or-later licence and third-party notices"

git add .gitignore .env.example .streamlit/config.toml requirements.txt requirements-dev.txt pytest.ini
git commit -m "Add project configuration, pinned dependencies and ignore rules"

git add app.py app_mode.py ui_service.py helper.py prompts.py schemas.py scoring.py evidence.py \
        matcher.py resume_generator.py resume_validator.py resume_formatter.py \
        cover_letter_generator.py pdf_exporter.py document_parser.py pdf_worker.py \
        cost_estimates.py examples/ scripts/
git commit -m "Add ResumeAI application with public demo and private live modes"

git add tests/
git commit -m "Add mocked test suite"

git add evaluations/
git commit -m "Add offline-first evaluation framework and security audit"

git add .github/ README.md CLAUDE.md docs/
git commit -m "Add CI workflow, documentation and screenshots"

git status                                   # must report a clean working tree
git log --oneline                            # 6 commits
```

Then create an **empty, public** repository named `resume-ai` on GitHub (no README, no
licence, no .gitignore: they already exist here), paste the description, and:

```bash
git remote add origin https://github.com/Chakri104/ResumeAI.git
git push -u origin main
```

After pushing, check that GitHub detects the licence as AGPL-3.0 and that the CI run turns
green, and browse the file list for anything private. If a secret were ever pushed, rotate
it in the Anthropic Console immediately. Deleting the file does not remove it from history.

## 3. Continuous integration

`.github/workflows/ci.yml` runs on pushes to `main` and on pull requests. It uses Python
3.12 and has read-only permissions, a 20-minute timeout, no secrets and
`RESUMEAI_MODE=demo`. The steps are: install `requirements-dev.txt`, `pip check`,
`pip-audit`, `pytest` and the offline evaluation.

Reading a failure:

| Failed step | Meaning | What to do |
|---|---|---|
| Install dependencies | a pin cannot be installed on Linux/3.12 | check the version exists; do not unpin blindly |
| pip check | conflicting versions | align the pins and re-run locally |
| pip-audit | a known advisory matches a pinned version | read the advisory, check whether ResumeAI uses the affected feature, upgrade to the fixed version and run the tests |
| Run the test suite | a behaviour regressed | run the named test locally with `pytest -x -k <name>` |
| Offline evaluation | a mocked scenario, a PDF check or the network guard failed | open the report (printed path) and read the failing scenario |

A green CI run means that the mocked behaviour and known-advisory checks passed. It does
not measure AI quality or prove that the app is secure.

## 4. Streamlit Community Cloud (public demo only)

Hosting terms, resource limits and availability are set by Streamlit/Snowflake and can
change; free hosting is not guaranteed.

1. Push the repository to GitHub (section 2), with `DEFAULT_SOURCE_URL` set.
2. Sign in at share.streamlit.io with GitHub and choose **Create app**, then **Deploy a
   public app from GitHub**.
3. Repository `Chakri104/ResumeAI`, branch `main`, main file path `app.py`. Optionally
   choose a custom subdomain such as `resume-ai-demo`.
4. **Advanced settings:** set the Python version to **3.12**. Leave **Secrets completely
   empty**: no `ANTHROPIC_API_KEY`, no `RESUMEAI_MODE`. Without them the app runs in the
   public demo mode and cannot make AI requests.
5. Deploy, then check on the live URL:
   - the "Public demo mode" banner and the "Public demo" sidebar badge
   - no upload option; the resume and job description are read-only; Analyse and
     Generate are disabled
   - View offline demo → edit → fact check → approve → Prepare PDF → PDF and TXT downloads
   - the footer shows the AGPL notice and a working **Source code** link to the same commit
   - light and dark themes (⋮ app menu), and a phone-sized window
6. Open the app's logs in the Cloud console: there should be no errors and no document text.
7. Add the app URL to the GitHub "About" box and the README.

Redeploy only from pushed commits on `main`, so that the source link always matches the
running code. Private live use stays on your own machine: never add an API key to the
hosted app. Live mode has no authentication, and its session limit resets with each new
browser session.

## 4b. Invite-only beta (Phase 11, in progress: do not deploy until the owner approves)

`RESUMEAI_MODE=beta`: every visitor gets the public demo; a visitor who signs in with Google
and whose **verified** email is in `RESUMEAI_BETA_EMAILS` gets live mode. Setup:

1. Google Cloud Console → APIs & Services → create an **OAuth client ID** (type "Web
   application"). Authorised redirect URI: `https://<your-app>.streamlit.app/oauth2callback`
   (locally `http://localhost:8501/oauth2callback`). Keep the consent screen in **Testing** and
   add each invitee as a test user (up to 100): Google then refuses everyone else as well.
2. Secrets (Streamlit Cloud → app → Settings → Secrets; locally `.streamlit/secrets.toml`,
   git-ignored). Root-level keys become environment variables:

   ```toml
   RESUMEAI_MODE = "beta"
   RESUMEAI_BETA_EMAILS = "friend@example.com, classmate@example.com"
   RESUMEAI_DATABASE_URL = "postgresql://<user>:<password>@<host>/<db>?sslmode=require"
   RESUMEAI_USER_HASH_KEY = "<at least 32 random characters>"
   RESUMEAI_USER_DAILY_LIMIT_USD = "1.00"       # optional, default 1.00, (0, 100]
   RESUMEAI_GLOBAL_MONTHLY_LIMIT_USD = "8.00"   # optional, default 8.00, (0, 100]
   RESUMEAI_PRIVACY_CONTACT = "privacy@example.com"   # required: published in the privacy notice
   RESUMEAI_DATA_REGION = "AWS US East (Ohio)"        # optional: your Neon region, shown in the notice
   ANTHROPIC_API_KEY = "..."
   ANTHROPIC_MODEL = "claude-sonnet-5-5"

   [auth]
   redirect_uri = "https://<your-app>.streamlit.app/oauth2callback"
   cookie_secret = "<long random string>"

   [auth.google]
   client_id = "..."
   client_secret = "..."
   server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"
   ```

3. Set the Anthropic Console spend limit (section 5) **before** adding the API key.
4. Never set `server.trustedUserHeaders` in a beta deployment: it lets request headers fill in
   the signed-in identity.

5. Persistent spending limits (Phase 11 step 2): create a free Postgres database (e.g. Neon;
   use its pooled connection string with `sslmode=require`), put it in `RESUMEAI_DATABASE_URL`
   and generate `RESUMEAI_USER_HASH_KEY` (`python -c "import secrets; print(secrets.token_hex(32))"`).
   Then create the ledger once from your machine (dry run first; the URL is never printed):

   ```bash
   python scripts/init_usage_db.py          # shows what would be created
   python scripts/init_usage_db.py --yes    # creates public.usage_ledger (idempotent)
   ```

   Before every paid request the app reserves its worst-case cost in the ledger (per user per
   UTC day, all users per UTC month) and settles the estimated actual cost afterwards. If the
   database is missing, misconfigured or unreachable, invited users are refused (nothing is
   sent). The ledger stores only an HMAC pseudonym of the email, the UTC day/month and amounts.
   Changing the hash key starts everyone's daily usage from zero. Keep the Anthropic Console
   spend limit as the real backstop: these limits use estimates.

6. Privacy notice, consent and deletion (Phase 11 step 3; see `docs/PRIVACY.md`): set
   `RESUMEAI_PRIVACY_CONTACT` (without it invited users are blocked) and, optionally,
   `RESUMEAI_DATA_REGION`. Re-run `python scripts/init_usage_db.py --yes` once to add the
   `consent_log` table (existing tables are untouched). Invited users must agree to the notice
   before live AI or PDF upload; the Account menu offers "Withdraw consent" and "Delete my data".
   Deleting data removes the consent rows and unlinks the user's ledger rows (amounts still count
   toward the global monthly limit). This also frees that user's remaining daily allowance for the
   day; acceptable because the global monthly cap still applies. Ledger rows older than about
   3 months (the current UTC month plus the two before it) are deleted automatically on every
   reservation; run `python scripts/init_usage_db.py --purge --yes` at least monthly as well, because
   an idle beta makes no reservations. Emailed deletion requests: `python scripts/delete_user_data.py EMAIL` (dry run),
   then `--yes`.

The per-session spending limit also still applies. Do not deploy beta mode until the owner
approves.

## 5. Provider-side spending limit (do this before any live use)

Steps from Anthropic's documentation (`/docs/en/api/rate-limits` and
`/docs/en/manage-claude/workspaces`, checked 2026-12-07):

1. Open **Spend limits** in the Claude Console: `platform.claude.com/spending/spend-limits`.
2. Next to your organisation's **Monthly spend limit**, click **Set limit** or **Adjust limit**
   and enter a small value, e.g. **$5** to match the project budget. It cannot exceed your
   tier's cap.
3. Optional, more contained: create a workspace just for ResumeAI and give it its own
   monthly spend limit (under **Workspace limits**). Create the project's API key in that
   workspace. Organisation limits still apply on top.
4. If Anthropic bills you directly, add an **email notification** at a lower amount (e.g. $2).

When a limit you set is reached, the API returns HTTP 400 (`invalid_request_error`, "You
have reached your specified ... API usage limits") until the limit resets or is raised.
ResumeAI shows that as a request error, and the usage it has already recorded is kept.

| Control | Where | Enforced by | What it covers |
|---|---|---|---|
| Console monthly spend limit (organisation or workspace) | Anthropic | the provider, on real billed usage | every request made with your key, from any program |
| `RESUMEAI_SESSION_BUDGET_USD` | the app | ResumeAI, before each request, using **estimates** | one browser session of live mode; a new session starts from $0 |
| `--max-usd` | the evaluation runner | the runner, before each request, using estimates plus reported usage | one evaluation run |

Only the first is a real cap. The client-side limits stop *this app* early, but they can't
see other programs using the same key, and their figures are estimates.

## 6. Live evaluation (paid; needs explicit approval)

Set a spend limit in the Anthropic Console first. All commands below without `--yes` are free
dry runs that print this plan and cost.

| Run | Command | Requests | Typical | Worst case |
|---|---|---|---|---|
| Five-case matching | `python -m evaluations.runner --live --yes --cases strong-01 partial-02 weak-01 grad-01 adv-01 --max-usd 1.50` | 7 | ~$0.26 | ~$1.34 |
| One full workflow | `python -m evaluations.runner --live --yes --cases strong-01 --operations cover_letter --save-outputs --max-usd 0.60` | 3 | ~$0.12 | ~$0.53 |
| Full matching (all cases) | `python -m evaluations.runner --live --yes --max-usd 3.00` | 29 | ~$1.08 | ~$5.48 |
| Budget-limited generation | `python -m evaluations.runner --live --yes --operations cover_letter --limit 3 --save-outputs --max-usd 1.00` | 9 | ~$0.35 | ~$1.60 |
| Consistency (3 repeats) | `python -m evaluations.runner --live --yes --cases strong-01 partial-02 weak-01 --repeats 3 --max-usd 1.00` | 9 | ~$0.31 | ~$1.66 |

- Worst case assumes that every request hits `max_tokens` and is retried once. Before each
  request, `--max-usd` stops the run if spending could cross the limit, so when the limit is
  lower than the worst case, the run may stop early. The remaining items are recorded as
  skipped, not hidden.
- `--save-outputs` saves the model's generated documents (fictional data only) beside the
  report in the git-ignored `outputs/evaluations/`, for the human review in
  `evaluations/HUMAN_REVIEW.md`. Without it, reports keep metrics and metadata only.
- The whole project budget is $5: run the five-case evaluation first and review it before
  anything larger.

## 7. Release checklist (updated 2026-12-07)

| Item | Status |
|---|---|
| Licence chosen: AGPL-3.0-or-later; official `LICENSE` text (byte-identical to gnu.org), `NOTICE`, SPDX headers in 52 Python files | Completed |
| Dependency, font and sample-data licence compatibility reviewed (`THIRD_PARTY_NOTICES.md`) | Completed |
| Licence footer and source link on every page (validated URL; tested) | Completed |
| Public demo inputs read-only (fictional samples only); sample resume and letter editable for the approval demo | Completed |
| Demo mode never exports the `.env` key into the process (tested) | Completed |
| Public demo is the default; live refused at UI and service layers; all three pending flags tested | Completed |
| Spending limit, estimates, detector fixes, PDF worker, upload restriction | Completed |
| 765 tests (+6 strict known-gap xfails); offline evaluation exit 0 (22/22, 12/12, 8/8, 0 network) | Completed (re-run after the two-request split) |
| `pip check` clean; pip-audit: no known vulnerabilities (52 packages) | Completed (point in time) |
| Browser checks: themes, narrow window, keyboard, demo workflow, edit/approve, downloads, restrictions (35/35) | Completed (scripted Chrome; repeat on the deployed URL) |
| README screenshots (fictional data, no metadata) | Completed |
| Secret and personal-information scan of the 83 files to be committed | Completed |
| Free dry runs of five-case matching and one full workflow | Completed |
| Set `DEFAULT_SOURCE_URL` to the real repository URL | Completed (`https://github.com/Chakri104/ResumeAI`) |
| Git identity configured (noreply email, repository-local) | Completed |
| Anthropic Console spend limit set | Completed (owner, 2026-12-07) |
| Screen-reader check | Pending (optional, manual) |
| Commits created | Completed |
| Public GitHub repository and push; first CI run | Completed (https://github.com/Chakri104/ResumeAI; CI passed) |
| Streamlit Community Cloud deployment (demo only) | Completed: https://chakri-resumeai.streamlit.app/ (no secrets; browser checks 35/35 on the deployed URL) |
| Five-case live pilot | Completed ($0.15; see `evaluations/PILOT_EVALUATION.md`) |
| Resume/letter generation live | Completed once: two-request split; 1 workflow, 4 requests, $0.089 (`evaluations/TWO_REQUEST_SPLIT_2026-12-07.md`) |
| Human review of the live workflow (resume + letter, strong-01) | Pending (owner) |
| Quality stage (Q1-Q5, P1-P3) and adversarial generation evaluation | Proposed; awaits approval |
| Human review of the 6 pilot analyses | Pending (owner) |
