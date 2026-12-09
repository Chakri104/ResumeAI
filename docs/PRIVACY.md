# Privacy (invite-only beta)

**The source of truth is the in-app notice, `privacy_notice.py`** (`NOTICE_VERSION`,
`notice_markdown()`). This page explains how to view it and what the operator has to do. It is
not legal advice.

## Viewing the notice

- In a beta deployment (`RESUMEAI_MODE=beta`), everyone can open **Privacy notice** at the bottom
  of the page, signed in or not. Invited users also find it in the **Account** menu.
- An invited user who has not agreed to the current version sees a consent panel above the
  workspace. Live AI and PDF upload stay off until they tick the box and click
  **Agree and continue**. The service layer checks the stored consent again before every paid
  request and before PDF parsing.
- Locally: `python -c "import privacy_notice as p; print(p.notice_markdown('you@example.com', None))"`.

Changing the notice in a way that matters: edit `privacy_notice.py` **and** bump
`NOTICE_VERSION`. Everyone is then asked to agree again.

## Owner checklist before inviting anyone

1. Set `RESUMEAI_PRIVACY_CONTACT` to an address you read (it is published in the notice).
   Without it, invited users are blocked.
2. Set `RESUMEAI_DATA_REGION` to your Neon project's region, e.g. `AWS US East (Ohio)`. If you
   leave it out, the notice says "a cloud region chosen by the operator".
3. Run `python scripts/init_usage_db.py --yes` once to create the `consent_log` table.
4. Have the notice text reviewed by someone qualified. It was written to match what the code
   does, but it is not legal advice.
5. UK: do the ICO data-protection-fee self-assessment (ico.org.uk) and keep the result.
6. Re-check the Anthropic data-retention wording in the notice (last checked 2026-12-08)
   before each new notice version.

## What is stored, and for how long

- `usage_ledger`: HMAC pseudonym of the email, UTC day and month, and the reserved and actual
  amounts. Rows older than the current UTC month plus the two before it (about 3 months) are
  deleted automatically on every reservation (`PostgresLimitStore.purge`). Because that only runs
  when the beta is used, also run `python scripts/init_usage_db.py --purge --yes` at least monthly.
- `consent_log`: the same pseudonym, the notice version, and the times consent was granted and
  withdrawn. Kept until the user deletes their data or the beta ends; when the beta ends, drop both
  tables.
- No emails, documents, prompts or AI output are stored in the database or logs.

## Handling an emailed deletion request

1. Check that the request comes from the address concerned (reply to it).
2. Dry run: `python scripts/delete_user_data.py person@example.com`
3. Delete: `python scripts/delete_user_data.py person@example.com --yes`. It prints only
   row counts, never the email, the pseudonym or the connection string. It needs the same
   `RESUMEAI_USER_HASH_KEY` as the app. "No records matched" (exit 3) means the address or the key is
   wrong, or nothing was ever stored: do not confirm erasure until you know which.
4. Reply to confirm. Tell them that copies held by Anthropic, Google or Streamlit follow those
   providers' own policies.

The script (and **Delete my data** in the app) runs one transaction. It deletes the user's
consent rows and replaces their pseudonym on the ledger rows with a constant, so the amounts
still count toward the global monthly limit. This also frees that user's remaining daily
allowance for the day, which is acceptable because the global monthly cap still applies. Remove
the address from `RESUMEAI_BETA_EMAILS` too if they should lose access. The email you type
stays in your shell history, so clear that entry if needed.
