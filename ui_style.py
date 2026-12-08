# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Stylesheet for the parts of the layout that the Streamlit theme cannot express.

Colours, fonts and radii live in .streamlit/config.toml. This module adds the app shell
(the green header bar, the white workspace, pastel status cards, document "paper"
previews, the profile timeline) and hover / focus polish.

Rules:
- The CSS is static text. It never contains user or model text; the only dynamic part is
  which of the fixed workspace views (`ui_assistant.VIEWS`) is hidden.
- Selectors target only `.st-key-<key>` classes of keyed containers (prefix `rai-` or
  `view-`) and plain HTML elements inside them, never Streamlit's private test IDs.
- Colours adapt to light and dark with `light-dark()`: Streamlit sets `color-scheme`
  on the app element for the active theme.
- Every transition is switched off for visitors who prefer reduced motion.

Workspace views stay mounted and are hidden with CSS instead of being skipped, so every
widget keeps its state (typed text, edits, approvals) while you switch between views.
"""

from __future__ import annotations

import streamlit as st

from ui_assistant import VIEWS

_CSS = """
.stApp {
  --rai-forest: #15382E;
  --rai-green: #36785B;
  --rai-surface: light-dark(#FFFFFF, #151B19);
  --rai-line: light-dark(#E3E7E5, #27302C);
  --rai-muted: light-dark(#5E6873, #9AA6A0);
  --rai-yellow: light-dark(#FBF3D5, #2A2512);
  --rai-lavender: light-dark(#EEEBFA, #211E33);
  --rai-blue: light-dark(#E6F0FA, #15222F);
  --rai-mint: light-dark(#E4F2EA, #14261F);
  --rai-amber: light-dark(#C08A2E, #E0B25C);
  --rai-avatar: light-dark(#15382E, #2F6B50);
}

/* Less empty space above the header bar (Streamlit's toolbar row stays clear of it) */
.stMainBlockContainer { padding-top: 3.75rem; }

/* Header bar ------------------------------------------------------------------ */
.st-key-rai-topbar {
  background: var(--rai-forest);
  border-radius: 14px;
  padding: 0.55rem 0.75rem 0.55rem 1rem;
  color: #FFFFFF;
}
.st-key-rai-topbar h1 {
  font-size: 1.08rem;
  font-weight: 600;
  letter-spacing: -0.01em;
  color: #FFFFFF;
  padding: 0;
  margin: 0;
  line-height: 1.6;
}
.st-key-rai-brand::before {
  content: "";
  flex: 0 0 auto;
  width: 1.1rem;
  height: 1.1rem;
  border-radius: 5px;
  background: #8BC2A5;
  box-shadow: inset -0.42rem -0.42rem 0 var(--rai-green);
}
.st-key-rai-topbar p { color: #DCE9E2; margin: 0; }
.st-key-rai-topbar .stMarkdown div { margin-bottom: 0 !important; }
.st-key-rai-topbar button {
  color: #FFFFFF;
  background: transparent;
  border-color: rgba(255, 255, 255, 0.28);
}
.st-key-rai-topbar button:not(:disabled):hover {
  background: rgba(255, 255, 255, 0.08);
  border-color: rgba(255, 255, 255, 0.5);
  color: #FFFFFF;
}
.st-key-rai-topbar button p { color: inherit; }
/* Disabled header buttons (e.g. Sign in when sign-in is not configured): still legible on the
   green bar (about 8:1), but visibly inactive. */
.st-key-rai-topbar button:disabled {
  color: rgba(255, 255, 255, 0.72);
  background: transparent;
  border-color: rgba(255, 255, 255, 0.2);
  border-style: dashed;
}
/* Mode badge: a light translucent chip, so it stays visible on the green bar in both themes.
   !important because Streamlit sets the badge colours as inline styles. */
.st-key-rai-topbar .stMarkdownBadge {
  background: rgba(255, 255, 255, 0.14) !important;
  border: 1px solid rgba(255, 255, 255, 0.4);
  color: #FFFFFF !important;
}

/* Workspace ------------------------------------------------------------------- */
.st-key-rai-workspace {
  background: var(--rai-surface);
  border-radius: 18px;
  padding: 1rem 1.6rem 2.2rem;
  box-shadow: 0 1px 2px rgba(23, 34, 31, 0.04), 0 10px 30px rgba(23, 34, 31, 0.05);
}
.st-key-rai-navrow {
  flex-wrap: nowrap;
  border-bottom: 1px solid var(--rai-line);
  padding-bottom: 0.7rem;
  margin-bottom: 0.6rem;
}
.st-key-rai-workspace h2 { letter-spacing: -0.015em; padding-top: 0.35rem; }

/* Workspace navigation: a radio group (role="radio", aria-checked) styled as tabs.
   The tabs wrap inside their own box, so the avatar always stays on the first row. */
.st-key-rai-navrow > .st-key-view { flex: 1 1 auto; min-width: 0; }
.st-key-rai-navrow > :has(> .st-key-rai-avatar) { flex: 0 0 auto; align-self: flex-start; margin-top: -0.15rem; }
.st-key-view [role="radiogroup"] { flex-wrap: wrap; overflow: visible; gap: 0.25rem; min-width: 0; }
.st-key-view [role="radio"] {
  border: 0;
  border-radius: 8px;
  background: transparent;
  color: var(--rai-muted);
  padding: 0.35rem 0.8rem;
}
.st-key-view [role="radio"]:not(:disabled):not([aria-checked="true"]):hover { background: light-dark(#F1F0EB, #1B2320); color: inherit; }
/* The active tab keeps its mint highlight on hover (outranks Streamlit's selected-hover rule) */
.stApp .st-key-view [role="radiogroup"] [role="radio"][aria-checked="true"] {
  background: var(--rai-mint);
  color: light-dark(#15382E, #CDE8DA);
  font-weight: 600;
}
/* Selected segmented options, pills and tabs: readable in both themes. The extra
   radiogroup step outranks Streamlit's own selected-pill colour (about 2.3:1 in dark). */
.stApp :is([role="radio"][aria-checked="true"], [role="tab"][aria-selected="true"]),
.stApp [role="radiogroup"] [role="radio"][aria-checked="true"] {
  color: light-dark(#15382E, #CDE8DA);
}
.st-key-rai-workspace h3 { letter-spacing: -0.01em; }

/* Avatars: initials in a circle (letters only, no user markup) */
.st-key-rai-avatar button {
  width: 2.35rem;
  height: 2.35rem;
  min-height: 0;
  border-radius: 50%;
  padding: 0;
  background: var(--rai-avatar);
  border-color: var(--rai-avatar);
  color: #FFFFFF;
  font-weight: 600;
}
.st-key-rai-avatar button p { color: #FFFFFF; font-size: 0.8rem; }
.st-key-rai-avatar-lg p {
  width: 4.5rem;
  height: 4.5rem;
  border-radius: 50%;
  display: grid;
  place-items: center;
  margin: 0;
  background: var(--rai-avatar);
  color: #FFFFFF;
  font-size: 1.35rem;
  font-weight: 600;
  letter-spacing: 0.02em;
}

/* Pastel information cards ------------------------------------------------------ */
[class*="st-key-rai-card-mint"], [class*="st-key-rai-card-yellow"], [class*="st-key-rai-card-lavender"], [class*="st-key-rai-card-blue"] {
  border-color: transparent;
  border-radius: 16px;
  transition: box-shadow 160ms ease, transform 160ms ease;
}
[class*="st-key-rai-card-mint"] { background: var(--rai-mint); }
[class*="st-key-rai-card-yellow"] { background: var(--rai-yellow); }
[class*="st-key-rai-card-lavender"] { background: var(--rai-lavender); }
[class*="st-key-rai-card-blue"] { background: var(--rai-blue); }
:is([class*="st-key-rai-card-mint"], [class*="st-key-rai-card-yellow"], [class*="st-key-rai-card-lavender"], [class*="st-key-rai-card-blue"]):hover {
  box-shadow: 0 6px 18px rgba(23, 34, 31, 0.07);
}
[class*="st-key-rai-panel"] { border-radius: 16px; }

/* Dashboard row: score card and status cards share a row (5:7) and stack when the
   workspace is too narrow for both (tablets with the assistant panel open, phones). */
.st-key-rai-dash-row > :has(> .st-key-rai-dash-score) { flex: 5 1 0; min-width: min(100%, 16rem); }
.st-key-rai-dash-row > :has(> .st-key-rai-dash-cards) { flex: 7 1 0; min-width: min(100%, 22rem); }

/* Missing requirements: restrained amber accent */
[class*="st-key-rai-missing-"] {
  border-left: 3px solid var(--rai-amber);
  border-radius: 10px;
}

/* Profile timeline ---------------------------------------------------------------- */
[class*="st-key-rai-tl-"] {
  position: relative;
  border-left: 2px solid var(--rai-line);
  padding-left: 1.1rem;
  margin-left: 0.35rem;
}
[class*="st-key-rai-tl-"]::before {
  content: "";
  position: absolute;
  left: -0.42rem;
  top: 0.35rem;
  width: 0.7rem;
  height: 0.7rem;
  border-radius: 50%;
  background: var(--rai-surface);
  border: 2px solid var(--rai-green);
}

/* Document previews: always a white sheet with dark text, like the exported file ---- */
.st-key-rai-paper, .st-key-rai-letter-paper {
  background: #FFFFFF;
  color: #17221F;
  border: 1px solid #E3E7E5;
  border-radius: 6px;
  padding: 2.6rem 2.8rem;
  min-height: 34rem;
  box-shadow: 0 1px 3px rgba(23, 34, 31, 0.08), 0 14px 36px rgba(23, 34, 31, 0.08);
  font-size: 0.88rem;
}
:is(.st-key-rai-paper, .st-key-rai-letter-paper) :is(p, li, span, strong, em, h1, h2, h3, h4, a) {
  color: #17221F;
}
:is(.st-key-rai-paper, .st-key-rai-letter-paper) p { font-size: 0.88rem; line-height: 1.55; }
.st-key-rai-paper h3 { font-size: 1.35rem; padding-top: 0; letter-spacing: -0.01em; }
.st-key-rai-paper h4 {
  font-size: 0.72rem;
  text-transform: uppercase;
  letter-spacing: 0.12em;
  color: #2F6B50;
  border-bottom: 1px solid #E3E7E5;
  padding: 1rem 0 0.3rem;
  margin-bottom: 0.4rem;
}

/* Assistant panel -------------------------------------------------------------- */
.st-key-rai-actions button > div, .st-key-rai-steps button > div { justify-content: flex-start; width: 100%; }
.st-key-rai-actions button {
  justify-content: flex-start;
  text-align: left;
  background: var(--rai-surface);
  border-color: var(--rai-line);
  transition: border-color 140ms ease, background-color 140ms ease;
}
.st-key-rai-actions button:not(:disabled):hover { border-color: var(--rai-green); }
.st-key-rai-steps button { justify-content: flex-start; min-height: 1.9rem; }
[class*="st-key-rai-label"] p {
  font-size: 0.72rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.1em;
  color: var(--rai-muted);
  margin: 0;
}

/* Interaction polish ------------------------------------------------------------ */
.st-key-rai-workspace button { transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease; }
.stApp :is(button, a, summary, input, textarea):focus-visible {
  outline: 2px solid var(--rai-green);
  outline-offset: 2px;
}
.st-key-rai-footer { padding: 1.4rem 0.4rem 0; }

@media (max-width: 640px) {
  .st-key-rai-workspace { padding: 0.75rem 0.85rem 1.5rem; border-radius: 14px; }
  .st-key-rai-paper, .st-key-rai-letter-paper { padding: 1.4rem 1.2rem; min-height: 0; }
}

@media (prefers-reduced-motion: reduce) {
  .stApp * { transition: none !important; animation: none !important; }
}
"""


def inject_styles(active_view: str) -> None:
    """Add the stylesheet and hide every workspace view except `active_view`."""
    # Hide each inactive view and its layout wrapper (which would otherwise keep a flex gap).
    hidden = ", ".join(f".st-key-view-{key}, div:has(> .st-key-view-{key})"
                       for key in VIEWS if key != active_view)
    st.html(f"<style>{_CSS}\n{hidden} {{ display: none !important; }}</style>")
