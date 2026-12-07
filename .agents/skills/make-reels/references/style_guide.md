# Short-Form Reel Style Guide

Target format: 30–45 second vertical video (`1080x1920`, spoken narration ~75–115 words at ~150 WPM).

## 1. Hook Rules (0–3 Seconds)

- **Lead with tension, not greetings.** Never open with *"Hey guys"*, *"In this video"*, or *"Today we're talking about"*.
- **Use a 1-sentence pattern interrupt** (under 12 words):
  - **Contrarian truth:** *"Most productivity apps actually make you slower."*
  - **Specific number / stakes:** *"One 3-line setting saved me 6 hours every week."*
  - **Curiosity gap:** *"Nobody tells you what happens when you stop doing X."*
  - **Direct callout:** *"If your mornings feel chaotic, watch the next 30 seconds."*
- **Make the first 8 words self-contained.** They appear on-screen immediately and must earn the next 5 seconds.

## 2. Pacing & Beat Structure

Structure every 30–45s script into 4 tight beats:

| Beat | Timing | Word Budget | Purpose |
| :--- | :--- | :--- | :--- |
| **Hook** | 0–3s | 8–14 words | Stop the scroll with a sharp claim or open loop. |
| **Setup / Escalation** | 3–12s | 20–30 words | Explain why the problem matters or raise the stakes. |
| **Core Payoff** | 12–34s | 35–55 words | Deliver 1–3 concrete steps, facts, or insights. |
| **Close / Loop** | 34–42s | 10–16 words | Land the takeaway + optional loop back or single CTA. |

- **One idea per reel.** Cut tangential details ruthlessly.
- **Short spoken sentences:** Aim for 5–12 words per sentence. Vary sentence length (short punch, slightly longer explanation, short punch).
- **Re-hook every ~8–10 seconds:** Use micro-transitions (*"Here is the catch."*, *"That part is easy. The real trap is next."*, *"Watch what changes when..."*) so attention never flatlines.
- **Show, don't hedge:** Replace weak qualifiers (*"kind of"*, *"sort of"*, *"maybe"*, *"I think"*) with crisp, direct verbs.

## 3. Narration & TTS Formatting Rules

Scripts are synthesized directly by `edge-tts` and transcribed word-by-word by `faster-whisper`:

- **Plain spoken text only** in `narration`. Do **not** include stage directions (`[cut to]`), speaker labels (`Host:`), emojis, hashtags, or Markdown (`**bold**`, `*italics*`).
- **Write for the ear:**
  - Spell out symbols and awkward abbreviations (`"percent"` instead of `"%"`, `"versus"` instead of `"vs."`, `"three X"` if `"3x"` sounds clipped, `"A I"` or `"AI"` consistently).
  - Use periods and commas deliberately to control breath pauses. Use a period for a crisp beat; avoid long run-on clauses.
  - Keep numbers natural (*"forty-two thousand"* or *"42,000"*—prefer clean whole numbers or rounded figures like *"nearly forty percent"*).
- **Caption readability:** Favor crisp words that stay readable when grouped in 2–4 word burned-in caption chunks.

## 4. Originality Standard

- Use outlier videos for **topic angles, emotional hooks, and structural pacing** only.
- Never copy phrases, anecdotes, or scripts verbatim from discovered Shorts. Synthesize fresh examples, clearer explanations, or a sharper angle.
