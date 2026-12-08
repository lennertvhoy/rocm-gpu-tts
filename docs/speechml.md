# SpeechML Reference

**SpeechML** is `rocm-gpu-tts`'s lightweight markup language: an SSML subset paired with plain-text shorthands, a Dutch/English text normalizer, and a hot-reloaded pronunciation lexicon.

Plain text always works without any XML wrapper. Numbers, percentages, units, currency, dates, times, years, and powers are expanded into spoken words in Dutch and English (for example, `12,5 %` → `"twaalf komma vijf procent"`). When used for live speech (`say` / `gpu-tts speak`), Markdown formatting, fenced code blocks, URLs, emails, and emoji are stripped automatically unless `--raw-text` is passed.

---

## XML Elements (`<speak>`)

Input starting with `<speak` or `<?xml` is parsed as XML. Unknown tags are ignored while their inner text is still spoken.

| Element | Effect |
|---|---|
| `<speak lang="nl" voice="nl-female" style="(warm, calm)" rate="0.9" volume="+2dB">` | Root element; sets defaults for all descendants (`xml:lang` also supported). |
| `<break time="800ms"/>`, `<break strength="strong"/>` | Inserts silence. Strengths: `none` (0 s), `x-weak` (0.1 s), `weak` (0.25 s), `medium` (0.5 s), `strong` (0.9 s), `x-strong` (1.4 s). |
| `<p>`, `<s>` | Paragraph boundary (0.55 s default pause) / sentence boundary (0.15 s pause). |
| `<sub alias="kjoebit">qubit</sub>` | Speaks the `alias` literally without further text normalization. |
| `<say-as interpret-as="cardinal\|ordinal\|digits\|characters\|spell-out\|date\|time\|verbatim" format="dmy\|mdy\|ymd">` | Explicit reading mode for numbers, spellings, dates, or times. |
| `<lang xml:lang="en">...</lang>` | Switches language and resets to that language's default voice. |
| `<voice name="nl-female">...</voice>` | Switches to a stored reference voice (`name="female"` resolves to `<lang>-female` if present). |
| `<prosody rate="slow\|0.8\|80%" volume="soft\|-6dB" style="(whispering)">` | Volume in dB (`x-soft`..`x-loud` or `±NdB`); `style` passes a VoxCPM voice-design description (switches to reference-only voice mode); **`rate` is applied in `tts-render` file mode only** (via `ffmpeg` `atempo`), not live streaming. |
| `<mark name="Chapter title"/>` | Emits a chapter timestamp marker embedded into MP3/M4A/OGG outputs by `tts-render`. |
| `<emphasis>`, `<phoneme>` | Accepted for SSML compatibility; inner text is spoken as written. |

---

## Plain-Text Shorthands

These shorthands work both in plain text and inside `<speak>...</speak>`:

- `[pauze 2]` / `[pause 800ms]` — inserts silence (seconds by default, or `ms`)
- `[hoofdstuk Title]` / `[chapter Title]` / `[mark Title]` — chapter marker for `tts-render`
- Blank line — paragraph break (`daemon.gap_paragraph`, default `0.55 s`)
- Lines starting with `#` — comments in script files rendered by `tts-render` (disable with `--keep-comments`)

---

## Pronunciation Lexicon

Place a tab-separated lexicon file at `${XDG_CONFIG_HOME:-~/.config}/rocm-gpu-tts/lexicon.tsv` (re-read automatically on file modification):

```tsv
# lang	word	spoken form
nl	qubit	kjoebit
nl	qubits	kjoebits
*	ROCm	rock em
```

- Column 1: language code (`nl`, `en`, or `*` for all languages)
- Column 2: exact whole-word match (case-sensitive)
- Column 3: spoken replacement

---

## Example Script

```xml
<speak lang="nl">
  <mark name="Inleiding"/>
  Welkom. <break time="600ms"/>
  Vandaag bespreken we <sub alias="kjoebits">qubits</sub> en 12,5 % van het licht.
  <lang xml:lang="en">This sentence switches cleanly to English with 42 tests.</lang>
  <prosody style="(whispering softly)" volume="soft">En dit klinkt zacht.</prosody>
</speak>
```
