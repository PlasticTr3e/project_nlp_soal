# DESIGN.md: Bank Soal Cerdas Indonesia (V3)

> Status: Draft direction established for owner review (owner selected fixed Dark theme: Meja Baca Malam).

## Design Read

Reading this as: academic question-bank workspace for Indonesian S1/D4 university students, in a printed Indonesian exam-booklet and scholarly archive visual language, dial ENERGY 2 / RHYTHM 2 / MOTION 1.

## Identity & Motif

- **Product:** Bank Soal Cerdas Indonesia (V3), a lightweight Indonesian university exam classifier (23 courses across 7 rumpun, 4,542 catalog questions) and similar-question finder.
- **Identity Motif (*Lembar Soal Ujian Kampus*):**
  1. Double-ruled editorial masthead (`3px double var(--border)`) framing the title, subtitle, and real catalog metadata strip.
  2. Boxed `A` to `D` multiple-choice option grid modeled on printed university exam booklets.
  3. Monospace catalog index stamps (`sample_id`, probabilities, thresholds, latency) reserved strictly for numeric and identifier metadata.

## Color System (WCAG AA Verified)

### Dark Theme (Meja Baca Malam)

| Token | Hex | Role & Contrast Evidence |
| :--- | :--- | :--- |
| `--bg` | `#141413` | Deep charcoal reading surface |
| `--surface` | `#1C1B1A` | Elevated verdict and question sheet background |
| `--surface-2` | `#262422` | Metadata strips, option boxes, secondary surfaces |
| `--ink` | `#F5F5F4` | Primary text (`16.90:1` on `#141413`, `15.76:1` on `#1C1B1A`) |
| `--ink-muted` | `#B5B0AA` | Secondary text (`7.99:1` on `#1C1B1A`, > 8.5:1 on `#141413`) |
| `--border` | `#8A847E` | Interactive borders (`4.99:1` on `#141413`, `4.65:1` on `#1C1B1A`, >= 3:1 non-text) |
| `--rule-subtle` | `#33302D` | Non-interactive decorative horizontal dividers only |
| `--accent` | `#93C5FD` | Soft Oxford Blue (`9.90:1` `#0F172A` on `#93C5FD`, `9.54:1` `#93C5FD` on `#1C1B1A`). Used only on primary CTA, active tab, focus ring, and rank-1 probability bar. |

### Semantic Status Stamps (Paired With Uppercase Text Labels)

- `mata_kuliah`: bg `#052E16`, fg `#BBF7D0` (`12.30:1`), border `#22C55E`
- `rumpun`: bg `#172554`, fg `#BFDBFE` (`10.34:1`), border `#60A5FA`
- `ditolak`: bg `#451A03`, fg `#FDE68A` (`12.03:1`), border `#F59E0B`

## Typography, Spacing, Layout & Elevation

- **Headings:** `'Newsreader', Georgia, 'Times New Roman', serif` (`clamp(1.6rem, 3.1vw, 2.2rem)` for `h1`)
- **Body & Controls:** `'Source Sans 3', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif`
- **Numeric / Codes Only:** `'IBM Plex Mono', Consolas, monospace`
- **Container & Breakpoints:** Centered `1080px` max width; Phone `<= 640px` (single column, stacked controls, min `44px` tap targets), Tablet `641px` to `960px` (2-column grids adapt cleanly), Desktop `> 960px` (asymmetric `1.35 : 1` verdict split and 2-column option grids).
- **Radius Hierarchy:** `6px` on verdict/question sheets, `4px` on inputs/buttons/option boxes, `3px` rectangular archival stamp on status tags.
- **Elevation:** Flat matte sheets by default; subtle elevation shadow (`0 2px 8px rgba(0, 0, 0, 0.35)`) reserved solely for the primary `Kartu Keputusan` verdict sheet.

## One-Line Decision Log (R-31)

- **Why this palette:** Deep charcoal (`#141413`) with Soft Oxford Blue (`#93C5FD`) provides a calm, high-contrast study surface without harsh glare.
- **Why this theme:** Owner-selected fixed dark theme for comfortable low-glare reading during study sessions.
- **Why this layout:** An asymmetric verdict-plus-probabilities split followed by a featured `#1` reference card and `#2` to `#5` supporting cards reflects the student's actual decision order (`RHYTHM 2`).
- **Why this typography:** Serif `Newsreader` headings give scholarly authority, `Source Sans 3` maximizes legibility for Indonesian stems and options, and `IBM Plex Mono` isolates machine identifiers and scores.
- **Why this spacing:** A `1080px` reading measure with distinct gaps between masthead, input sheet, verdict row, and catalog list uses whitespace structurally without wasting viewport width.
- **Why use sheet containers:** Crisp bordered sheets separate each discrete exam question and its 2x2 `A` to `D` option grid without floating shadows everywhere.
- **Why zero decorative icons or illustrations:** Removing generic emojis and decorative icons keeps every visual mark functional and faithful to a serious academic study tool.
