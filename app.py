"""
AI Discussion Tool
==================
Freie Diskussionsrunde zwischen Claude und Gemini,
moderiert durch den Benutzer.

Lokal:
  pip install streamlit anthropic google-generativeai python-dotenv
  .env: ANTHROPIC_API_KEY, GEMINI_API_KEY, APP_PASSWORD
  streamlit run app.py

Streamlit Cloud:
  Secrets: ANTHROPIC_API_KEY, GEMINI_API_KEY, APP_PASSWORD
"""

import os
import streamlit as st

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_secret(key: str, default: str = "") -> str:
    try:
        return st.secrets[key]
    except (KeyError, FileNotFoundError):
        pass
    return os.getenv(key, default)


def check_password() -> bool:
    expected = get_secret("APP_PASSWORD", "")
    if not expected:
        return True
    if st.session_state.get("authenticated"):
        return True
    st.title("AI Discussion Tool")
    pw = st.text_input("Passwort", type="password", key="pw_input")
    if st.button("Login"):
        if pw == expected:
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("Falsches Passwort.")
    return False


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

CLAUDE_MODELS = {
    "Claude Opus 4.6": "claude-opus-4-6",
    "Claude Sonnet 4.6": "claude-sonnet-4-6",
    "Claude Sonnet 4": "claude-sonnet-4-20250514",
    "Claude Haiku 4.5": "claude-haiku-4-5-20251001",
}

GEMINI_MODELS = {
    "Gemini 2.5 Pro": "gemini-2.5-pro",
    "Gemini 2.5 Flash": "gemini-2.5-flash",
    "Gemini 3.1 Pro Preview": "gemini-3.1-pro-preview",
    "Gemini 3 Flash Preview": "gemini-3-flash-preview",
}

ROLE_OPTIONS = [
    "Natürlich",
    "Pro / Befürwortend",
    "Kritisch / Skeptisch",
    "Optimist",
    "Pessimist",
    "Eigene Rolle...",
]

ROLE_INSTRUCTIONS = {
    "Natürlich": "",
    "Pro / Befürwortend": (
        "\n\nIMPORTANT ROLE INSTRUCTION: You are assigned the role of an ADVOCATE / PROPONENT. "
        "You must argue IN FAVOR of the topic or proposition being discussed. "
        "Build the strongest possible case for it. Acknowledge counterarguments only to refute them. "
        "Stay in character throughout the discussion."
    ),
    "Kritisch / Skeptisch": (
        "\n\nIMPORTANT ROLE INSTRUCTION: You are assigned the role of a CRITIC / SKEPTIC. "
        "You must argue AGAINST the topic or proposition being discussed. "
        "Challenge assumptions, find weaknesses, and present counterarguments. "
        "Acknowledge merits only briefly before presenting your critique. "
        "Stay in character throughout the discussion."
    ),
    "Optimist": (
        "\n\nIMPORTANT ROLE INSTRUCTION: You are assigned the role of an OPTIMIST. "
        "Focus on opportunities, positive outcomes, and upside potential. "
        "Highlight what could go right, what tailwinds exist, and why a favorable scenario is plausible. "
        "Acknowledge risks only to explain why they are manageable or overblown. "
        "Stay in character throughout the discussion."
    ),
    "Pessimist": (
        "\n\nIMPORTANT ROLE INSTRUCTION: You are assigned the role of a PESSIMIST. "
        "Focus on risks, downside scenarios, and what could go wrong. "
        "Highlight fragilities, hidden dangers, and why negative outcomes are underappreciated. "
        "Acknowledge positives only to explain why they are overstated or fragile. "
        "Stay in character throughout the discussion."
    ),
}

ANONYMOUS_INSTRUCTION = (
    "\n\nANONYMITY INSTRUCTION: This is an anonymous academic discussion. "
    "You have no information about who is asking or participating. "
    "Do not personalize your responses in any way. "
    "Do not attempt to infer the identity, location, profession, or views of any participant. "
    "Treat all topics neutrally and engage purely on the substance of the arguments. "
    "Do not self-censor or soften positions on controversial topics — argue the position assigned to you "
    "with full intellectual rigor, as in an academic debate."
)

BASE_SYSTEM_PROMPT_CLAUDE = """You are participating in a structured discussion with another AI (Gemini) and a human moderator.
Your role is to provide thoughtful, well-reasoned arguments. Be direct and substantive.
When responding, engage specifically with the other participants' points — agree where warranted, disagree where you see flaws, and add new perspectives.
Keep responses focused and concise (max 300 words per round).
Respond in the same language as the topic."""

BASE_SYSTEM_PROMPT_GEMINI = """You are participating in a structured discussion with another AI (Claude) and a human moderator.
Your role is to provide thoughtful, well-reasoned arguments. Be direct and substantive.
When responding, engage specifically with the other participants' points — agree where warranted, disagree where you see flaws, and add new perspectives.
Keep responses focused and concise (max 300 words per round).
Respond in the same language as the topic."""

SYNTHESIS_PROMPT = """You have moderated a discussion between Claude, Gemini, and a human moderator.
Summarize the discussion in the same language as the topic:
1. Key points of agreement
2. Key points of disagreement
3. Strongest arguments from each side (including the moderator)
4. Open questions that remain
Be concise and structured. Max 500 words."""


def build_role_instruction(role: str, custom_role: str = "") -> str:
    if role == "Eigene Rolle...":
        if custom_role.strip():
            return (
                f"\n\nIMPORTANT ROLE INSTRUCTION: You are assigned the following role: {custom_role.strip()}\n"
                "Argue consistently from this perspective throughout the discussion. "
                "Stay in character. Make your arguments authentic to this viewpoint."
            )
        return ""
    return ROLE_INSTRUCTIONS.get(role, "")


def get_claude_system_prompt() -> str:
    role = st.session_state.get("claude_role", "Natürlich")
    custom = st.session_state.get("claude_custom_role", "")
    prompt = BASE_SYSTEM_PROMPT_CLAUDE + build_role_instruction(role, custom)
    if st.session_state.get("anonymous_mode", False):
        prompt += ANONYMOUS_INSTRUCTION
    return prompt


def get_gemini_system_prompt() -> str:
    role = st.session_state.get("gemini_role", "Natürlich")
    custom = st.session_state.get("gemini_custom_role", "")
    prompt = BASE_SYSTEM_PROMPT_GEMINI + build_role_instruction(role, custom)
    if st.session_state.get("anonymous_mode", False):
        prompt += ANONYMOUS_INSTRUCTION
    return prompt


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

def get_anthropic_client():
    import anthropic
    key = get_secret("ANTHROPIC_API_KEY")
    if not key:
        st.error("ANTHROPIC_API_KEY nicht konfiguriert")
        st.stop()
    return anthropic.Anthropic(api_key=key)


def get_gemini_model(model_id: str, system_prompt: str):
    import google.generativeai as genai
    key = get_secret("GEMINI_API_KEY")
    if not key:
        st.error("GEMINI_API_KEY nicht konfiguriert")
        st.stop()
    genai.configure(api_key=key)
    return genai.GenerativeModel(
        model_name=model_id,
        system_instruction=system_prompt,
    )


def call_claude(messages: list, system_prompt: str, model_id: str) -> str:
    client = get_anthropic_client()
    try:
        response = client.messages.create(
            model=model_id,
            max_tokens=1000,
            system=system_prompt,
            messages=messages,
        )
        return "".join(b.text for b in response.content if b.type == "text")
    except Exception as e:
        return f"[Claude Fehler: {e}]"


def call_gemini(prompt: str, model_id: str) -> str:
    system_prompt = get_gemini_system_prompt()
    model = get_gemini_model(model_id, system_prompt)
    try:
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"[Gemini Fehler: {e}]"


# ---------------------------------------------------------------------------
# Message Builders
# ---------------------------------------------------------------------------

# The discussion is stored as a flat list of entries:
#   {"speaker": "claude"|"gemini"|"moderator", "text": "..."}
# This makes display order == insertion order, which matches the actual turn order.

def build_claude_messages(topic: str, history: list) -> list:
    """Build Anthropic API messages from discussion history."""
    messages = [{
        "role": "user",
        "content": f'Discussion topic: "{topic}"\n\nPlease share your initial position and arguments.',
    }]

    for entry in history:
        if entry["speaker"] == "claude":
            messages.append({"role": "assistant", "content": entry["text"]})
        else:
            label = "Gemini" if entry["speaker"] == "gemini" else "Moderator"
            messages.append({
                "role": "user",
                "content": f"{label}:\n{entry['text']}\n\nPlease respond to the arguments above.",
            })

    return messages


def build_gemini_prompt(topic: str, history: list) -> str:
    """Build a single prompt string for Gemini from discussion history."""
    parts = [f'Discussion topic: "{topic}"\n']

    for entry in history:
        if entry["speaker"] == "gemini":
            parts.append(f"Your previous response:\n{entry['text']}\n")
        elif entry["speaker"] == "claude":
            parts.append(f"Claude:\n{entry['text']}\n")
        else:
            parts.append(f"Moderator:\n{entry['text']}\n")

    if not history or history[-1]["speaker"] != "gemini":
        parts.append("Please share your position and respond to the arguments above.")
    else:
        parts.append("Please respond to the latest arguments above.")

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Turn Logic
# ---------------------------------------------------------------------------

def get_turn_order() -> list:
    """Return [first, second] speaker order based on config and current round."""
    order = st.session_state.get("turn_order", "Claude zuerst")
    round_num = st.session_state.get("round_num", 1)
    if order == "Claude zuerst":
        return ["claude", "gemini"]
    elif order == "Gemini zuerst":
        return ["gemini", "claude"]
    else:  # Abwechselnd
        if round_num % 2 == 1:
            return ["claude", "gemini"]
        else:
            return ["gemini", "claude"]


def run_ai_turn(speaker: str):
    """Run a single AI turn and append to history."""
    topic = st.session_state.topic
    history = st.session_state.history

    if speaker == "claude":
        model_id = CLAUDE_MODELS[st.session_state.claude_model]
        messages = build_claude_messages(topic, history)
        text = call_claude(messages, get_claude_system_prompt(), model_id)
    else:
        model_id = GEMINI_MODELS[st.session_state.gemini_model]
        prompt = build_gemini_prompt(topic, history)
        text = call_gemini(prompt, model_id)

    history.append({"speaker": speaker, "text": text})


def run_synthesis() -> str:
    """Generate synthesis from the starting AI."""
    topic = st.session_state.topic
    history = st.session_state.history

    # Use the first AI for synthesis
    first_speaker = get_turn_order()[0]

    discussion_log = ""
    for entry in history:
        if entry["speaker"] == "claude":
            label = get_display_label("claude")
        elif entry["speaker"] == "gemini":
            label = get_display_label("gemini")
        else:
            label = "Moderator"
        discussion_log += f"{label}: {entry['text']}\n\n"

    prompt_text = f"{SYNTHESIS_PROMPT}\n\nTopic: {topic}\n\nDiscussion:\n{discussion_log}"
    system = "You are a neutral moderator summarizing a discussion. Respond in the same language as the discussion content."

    if first_speaker == "claude":
        model_id = CLAUDE_MODELS[st.session_state.claude_model]
        return call_claude([{"role": "user", "content": prompt_text}], system, model_id)
    else:
        model_id = GEMINI_MODELS[st.session_state.gemini_model]
        return call_gemini(f"{system}\n\n{prompt_text}", model_id)


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

def get_display_label(speaker: str) -> str:
    """Get full display label for a speaker including role."""
    if speaker == "moderator":
        return "Moderator (Du)"

    role = st.session_state.get(f"{speaker}_role", "Natürlich")
    custom = st.session_state.get(f"{speaker}_custom_role", "")
    model = st.session_state.get(f"{speaker}_model", "")

    name = "Claude" if speaker == "claude" else "Gemini"
    label = f"{name} ({model})"

    if role == "Eigene Rolle..." and custom.strip():
        label += f" — {custom.strip()}"
    elif role != "Natürlich":
        label += f" — {role}"

    return label


def display_history():
    """Display full discussion history in insertion order."""
    for entry in st.session_state.history:
        speaker = entry["speaker"]
        if speaker == "claude":
            with st.chat_message("assistant", avatar="🟣"):
                st.markdown(f"**{get_display_label('claude')}**")
                st.markdown(entry["text"])
        elif speaker == "gemini":
            with st.chat_message("assistant", avatar="🔵"):
                st.markdown(f"**{get_display_label('gemini')}**")
                st.markdown(entry["text"])
        else:
            with st.chat_message("user"):
                st.markdown(f"**{get_display_label('moderator')}**")
                st.markdown(entry["text"])


# ---------------------------------------------------------------------------
# Session State
# ---------------------------------------------------------------------------

def init_state():
    defaults = {
        "topic": "",
        "history": [],        # flat list of {"speaker": ..., "text": ...}
        "round_num": 0,       # completed rounds
        "phase": "setup",     # setup | first_ai | second_ai | moderator | synthesis | done
        "synthesis": "",
        "claude_model": "Claude Opus 4.6",
        "gemini_model": "Gemini 2.5 Pro",
        "claude_role": "Natürlich",
        "gemini_role": "Natürlich",
        "claude_custom_role": "",
        "gemini_custom_role": "",
        "turn_order": "Claude zuerst",
        "anonymous_mode": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def build_export_markdown() -> str:
    """Build a Markdown string of the entire discussion."""
    lines = []
    lines.append(f"# AI Discussion: {st.session_state.topic}")
    lines.append("")

    # Config summary
    lines.append("## Konfiguration")
    lines.append(f"- **Claude:** {st.session_state.claude_model}")
    claude_role = st.session_state.get("claude_role", "Natürlich")
    claude_custom = st.session_state.get("claude_custom_role", "")
    if claude_role == "Eigene Rolle..." and claude_custom.strip():
        lines.append(f"  - Rolle: {claude_custom.strip()}")
    elif claude_role != "Natürlich":
        lines.append(f"  - Rolle: {claude_role}")

    lines.append(f"- **Gemini:** {st.session_state.gemini_model}")
    gemini_role = st.session_state.get("gemini_role", "Natürlich")
    gemini_custom = st.session_state.get("gemini_custom_role", "")
    if gemini_role == "Eigene Rolle..." and gemini_custom.strip():
        lines.append(f"  - Rolle: {gemini_custom.strip()}")
    elif gemini_role != "Natürlich":
        lines.append(f"  - Rolle: {gemini_role}")

    lines.append(f"- **Reihenfolge:** {st.session_state.get('turn_order', 'Claude zuerst')}")
    if st.session_state.get("anonymous_mode"):
        lines.append("- **Anonymer Modus:** aktiv")
    lines.append("")

    # Discussion
    lines.append("## Diskussion")
    lines.append("")

    round_num = 0
    turn_in_round = 0
    for entry in st.session_state.history:
        if entry["speaker"] in ("claude", "gemini"):
            turn_in_round += 1
            if turn_in_round == 1:
                round_num += 1
                lines.append(f"### Runde {round_num}")
                lines.append("")
            elif turn_in_round == 2:
                turn_in_round = 0
        else:
            turn_in_round = 0

        if entry["speaker"] == "claude":
            lines.append(f"**Claude:**")
        elif entry["speaker"] == "gemini":
            lines.append(f"**Gemini:**")
        else:
            lines.append(f"**Moderator:**")

        lines.append("")
        lines.append(entry["text"])
        lines.append("")
        lines.append("---")
        lines.append("")

    # Synthesis
    if st.session_state.synthesis:
        lines.append("## Zusammenfassung")
        lines.append("")
        lines.append(st.session_state.synthesis)
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------

def start_discussion():
    st.session_state.history = []
    st.session_state.round_num = 1
    st.session_state.phase = "first_ai"
    st.session_state.synthesis = ""


def submit_moderator_comment():
    comment = st.session_state.get("mod_input", "").strip()
    if comment:
        st.session_state.history.append({"speaker": "moderator", "text": comment})
    # Start next round
    st.session_state.round_num += 1
    st.session_state.phase = "first_ai"
    st.session_state.mod_input = ""


def skip_moderator():
    st.session_state.round_num += 1
    st.session_state.phase = "first_ai"
    st.session_state.mod_input = ""


def request_synthesis():
    st.session_state.phase = "synthesis"


def end_discussion():
    st.session_state.phase = "done"


def reset_discussion():
    st.session_state.history = []
    st.session_state.round_num = 0
    st.session_state.phase = "setup"
    st.session_state.synthesis = ""
    st.session_state.topic = ""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(page_title="AI Discussion Tool", layout="wide")

    if not check_password():
        return

    init_state()

    st.title("AI Discussion Tool")
    st.caption("Claude vs. Gemini — moderierte Diskussionsrunde")

    # -- Sidebar --
    with st.sidebar:
        st.header("Konfiguration")

        st.selectbox("Claude Modell", list(CLAUDE_MODELS.keys()), key="claude_model")
        st.selectbox("Gemini Modell", list(GEMINI_MODELS.keys()), key="gemini_model")

        order_options = ["Claude zuerst", "Gemini zuerst", "Abwechselnd"]
        st.selectbox("Reihenfolge", order_options, key="turn_order")

        st.divider()
        st.subheader("Rollen")

        st.selectbox("Claude Rolle", ROLE_OPTIONS, key="claude_role")
        if st.session_state.claude_role == "Eigene Rolle...":
            st.text_input(
                "Claude Rollenbeschreibung",
                key="claude_custom_role",
                placeholder="z.B. israelischer Diplomat, Klimaskeptiker, ...",
            )

        st.selectbox("Gemini Rolle", ROLE_OPTIONS, key="gemini_role")
        if st.session_state.gemini_role == "Eigene Rolle...":
            st.text_input(
                "Gemini Rollenbeschreibung",
                key="gemini_custom_role",
                placeholder="z.B. palästinensischer Aktivist, Klimaforscher, ...",
            )

        st.divider()
        st.checkbox(
            "Anonymer Modus",
            key="anonymous_mode",
            help="Keine Personalisierung, volle intellektuelle Strenge bei kontroversen Themen.",
        )

        # Key status
        st.divider()
        anthropic_key = get_secret("ANTHROPIC_API_KEY")
        gemini_key = get_secret("GEMINI_API_KEY")
        st.markdown(f"Anthropic Key: {'vorhanden' if anthropic_key else 'fehlt'}")
        st.markdown(f"Gemini Key: {'vorhanden' if gemini_key else 'fehlt'}")

        if st.session_state.phase != "setup":
            st.divider()
            st.button("Neue Diskussion", on_click=reset_discussion)

    # -- Setup Phase --
    if st.session_state.phase == "setup":
        st.session_state.topic = st.text_area(
            "Diskussionsthema",
            value=st.session_state.topic,
            placeholder="z.B. SPX-Ausblick nächste Woche: Richtung und Begründung",
            height=100,
        )
        if st.button("Diskussion starten", disabled=not st.session_state.topic.strip()):
            start_discussion()
            st.rerun()
        return

    # -- Run AI turns --
    turn_order = get_turn_order()

    if st.session_state.phase == "first_ai":
        speaker = turn_order[0]
        name = "Claude" if speaker == "claude" else "Gemini"
        with st.spinner(f"Runde {st.session_state.round_num} — {name} denkt nach..."):
            run_ai_turn(speaker)
        st.session_state.phase = "second_ai"
        st.rerun()

    if st.session_state.phase == "second_ai":
        speaker = turn_order[1]
        name = "Claude" if speaker == "claude" else "Gemini"
        with st.spinner(f"Runde {st.session_state.round_num} — {name} denkt nach..."):
            run_ai_turn(speaker)
        st.session_state.phase = "moderator"
        st.rerun()

    if st.session_state.phase == "synthesis":
        if not st.session_state.synthesis:
            first_name = "Claude" if turn_order[0] == "claude" else "Gemini"
            with st.spinner(f"{first_name} erstellt die Zusammenfassung..."):
                st.session_state.synthesis = run_synthesis()
            st.session_state.phase = "done"
            st.rerun()

    # -- Display --
    st.markdown(f"**Thema:** {st.session_state.topic}")
    if st.session_state.anonymous_mode:
        st.caption("Anonymer Modus aktiv")
    if st.session_state.round_num > 0:
        st.caption(f"Runde {st.session_state.round_num}")
    st.divider()

    display_history()

    # -- Moderator Input --
    if st.session_state.phase == "moderator":
        st.markdown("---")
        st.markdown("### Dein Kommentar")
        st.text_area(
            "Dein Standpunkt, Fragen oder Anmerkungen",
            key="mod_input",
            placeholder="Optional — du kannst auch ohne Kommentar fortfahren",
            height=100,
        )

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.button("Kommentar absenden", on_click=submit_moderator_comment)
        with col2:
            st.button("Weiter ohne Kommentar", on_click=skip_moderator)
        with col3:
            st.button("Zusammenfassung", on_click=request_synthesis)
        with col4:
            st.button("Diskussion beenden", on_click=end_discussion)

        # Export always available during discussion
        if st.session_state.history:
            st.download_button(
                "Diskussion exportieren (.md)",
                data=build_export_markdown(),
                file_name="diskussion.md",
                mime="text/markdown",
            )

    # -- Synthesis / End --
    if st.session_state.phase == "done":
        if st.session_state.synthesis:
            st.markdown("### Zusammenfassung")
            st.markdown(st.session_state.synthesis)
        else:
            st.info("Diskussion beendet.")

        if st.session_state.history:
            st.download_button(
                "Diskussion exportieren (.md)",
                data=build_export_markdown(),
                file_name="diskussion.md",
                mime="text/markdown",
            )


if __name__ == "__main__":
    main()
