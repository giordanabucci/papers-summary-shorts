import json
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image


def _load_figure_thumbnails(figures, max_size=512):
    """Carrega miniaturas das figuras extraídas para enviar ao Gemini multimodal."""
    thumbs = []
    for fig in figures:
        path = fig['path']
        if not os.path.exists(path):
            continue
        with Image.open(path) as img:
            rgb = img.convert('RGB')
            rgb.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            thumbs.append((fig, rgb.copy()))
    return thumbs


def _count_words(storyboard):
    return sum(len(s.get('narration', '').split()) for s in storyboard.get('scenes', []))


def _sanitize_storyboard(storyboard, manifest):
    num_pages = max(1, len(manifest.get('pages', [])))
    num_figs = len(manifest.get('figures', []))

    storyboard.setdefault('short_title', manifest.get('title', 'Research Paper')[:52])
    storyboard.setdefault(
        'category_badge',
        f"arXiv • {manifest.get('primary_category', 'cs.AI')}"
    )

    cleaned_scenes = []
    for idx, scene in enumerate(storyboard.get('scenes', []), start=1):
        narration = (scene.get('narration') or '').strip()
        if not narration:
            continue

        bg_page = scene.get('bg_page', 0)
        if not isinstance(bg_page, int) or bg_page < 0 or bg_page >= num_pages:
            bg_page = (idx - 1) % num_pages

        overlay = scene.get('overlay') or {'type': 'none'}
        ov_type = overlay.get('type', 'none')
        if ov_type == 'figure':
            fig_idx = overlay.get('fig_index')
            if not isinstance(fig_idx, int) or fig_idx < 0 or fig_idx >= num_figs:
                overlay = {'type': 'none'}
        elif ov_type == 'stat_callout':
            if not overlay.get('stat_value'):
                overlay = {'type': 'none'}
        else:
            overlay = {'type': 'none'}

        emphasis = scene.get('emphasis_phrases') or []
        if not isinstance(emphasis, list):
            emphasis = []
        emphasis = [str(p).strip() for p in emphasis if str(p).strip()]

        cleaned_scenes.append({
            'id': idx,
            'role': scene.get('role', 'body'),
            'narration': narration,
            'bg_page': bg_page,
            'overlay': overlay,
            'emphasis_phrases': emphasis,
        })

    storyboard['scenes'] = cleaned_scenes
    return storyboard


def generate_script(
    meta_path='workspace/paper_meta.txt',
    manifest_path='workspace/assets_manifest.json',
    out_path='workspace/storyboard.json',
    model='gemini-2.5-flash',
    min_words=245,
):
    load_dotenv()
    api_key = (os.getenv('GEMINI_API_KEY') or '').strip()
    if not api_key:
        raise ValueError(
            'GEMINI_API_KEY não encontrada. Preencha a chave no arquivo .env antes de rodar.'
        )

    with open(manifest_path, 'r', encoding='utf-8') as f:
        manifest = json.load(f)

    with open(meta_path, 'r', encoding='utf-8') as f:
        paper_content = f.read()[:30_000]

    client = genai.Client(api_key=api_key)
    fig_thumbs = _load_figure_thumbnails(manifest.get('figures', []))

    num_pages = len(manifest.get('pages', []))
    fig_summary = '\n'.join(
        f"- Figure {f['index']}: from page {f['page']} ({f['width']}x{f['height']}px)"
        for f in manifest.get('figures', [])
    ) or '(No raster figures extracted — use stat_callout or none overlays.)'

    instructions = f"""You are a technical video director and scriptwriter creating an engaging, high-retention vertical YouTube Short (1 minute 35 seconds to 2 minutes 10 seconds long) explaining a Computer Science research paper.

Target length: **260 to 330 words total** across **8 to 11 scenes** (minimum 250 words so the spoken narration lasts at least 95 seconds at ~155 WPM).

Available visual assets:
- Background PDF pages: 0 to {max(0, num_pages - 1)} (shown scrolling slowly in the background)
- Extracted figures (thumbnails attached below):
{fig_summary}

Strict rules:
1. Write the narration in natural, conversational, punchy **English** — clear and technically accurate without sounding like an academic abstract.
2. Structure the narrative arc across 8 to 11 scenes:
   - Scene 1 (`hook`): Immediate 5-8s hook about the real problem or surprising result.
   - Scenes 2-3 (`problem` / `gap`): Why existing approaches fail or hit a bottleneck.
   - Scenes 4-6 (`method` / `architecture`): Step-by-step intuition of the paper's method.
   - Scenes 7-8 (`result`): Real benchmark numbers and metrics strictly from the paper (NEVER invent numbers).
   - Final scene (`limitation` / `takeaway`): Practical implication or sharp closing question.
3. **Visual-speech alignment**:
   - Inspect the attached figure thumbnails carefully. ONLY pick `overlay.type = "figure"` when the figure is visually clear, informative, and directly matches what the narrator is explaining in THAT scene. Ignore tiny logos, decorative icons, or illegible tables.
   - Use `overlay.type = "stat_callout"` (with a bold `stat_value` like `"+18.4%"` or `"3.2x"` and a short `stat_label`) for key quantitative results or striking facts.
   - Use `overlay.type = "none"` when letting the scrolling paper page breathe (e.g., hook or takeaway).
   - Set `bg_page` to the page index most relevant to that scene (vary pages across scenes so the video feels alive).
4. **Emphasis phrases**: For each scene, list 1 to 3 short exact phrases (2-4 words each, verbatim from `narration`) that deserve enlarged, high-impact subtitle styling (key numbers, breakthroughs, contrast words).
5. In `narration`, write clean spoken English only — no stage directions, no brackets, no emojis, no markdown. Spell out awkward symbols so TTS reads them naturally (e.g., "18.4 percent" or "3.2 times faster").

Return ONLY valid JSON matching this exact schema:
{{
  "short_title": "Punchy short title (max 50 chars)",
  "category_badge": "arXiv • {manifest.get('primary_category', 'cs.AI')}",
  "scenes": [
    {{
      "id": 1,
      "role": "hook",
      "narration": "Spoken English narration for this scene...",
      "bg_page": 0,
      "overlay": {{
        "type": "figure | stat_callout | none",
        "fig_index": 0,
        "caption": "Short 3-6 word figure label (if type=figure)",
        "stat_value": "+18.4% (if type=stat_callout)",
        "stat_label": "Short metric description (if type=stat_callout)"
      }},
      "emphasis_phrases": ["exact phrase from narration"]
    }}
  ]
}}

Paper text:
{paper_content}
"""

    contents = [instructions]
    for fig, thumb in fig_thumbs:
        contents.append(f"Figure {fig['index']} (extracted from page {fig['page']}):")
        contents.append(thumb)

    config = types.GenerateContentConfig(
        response_mime_type='application/json',
        temperature=0.4,
    )

    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=config,
    )
    storyboard = json.loads(response.text)

    # Garante duração mínima (>= 1m30s ≈ 245+ palavras)
    word_count = _count_words(storyboard)
    if word_count < min_words:
        print(f'Roteiro veio curto ({word_count} palavras). Expandindo para atingir 1m30s+...')
        expand_prompt = (
            f'The storyboard below only has {word_count} words, which is too short (under 90 seconds). '
            f'Expand the technical explanations and results across the scenes to reach 270 to 330 words total, '
            f'keeping the exact same JSON schema, valid page/figure indices, and factual accuracy from the paper.\n\n'
            f'Current JSON:\n{json.dumps(storyboard, ensure_ascii=False)}'
        )
        retry_resp = client.models.generate_content(
            model=model,
            contents=[instructions, expand_prompt],
            config=config,
        )
        storyboard = json.loads(retry_resp.text)

    storyboard = _sanitize_storyboard(storyboard, manifest)
    final_words = _count_words(storyboard)
    est_seconds = int(final_words / 2.6)  # ~156 WPM no Kokoro

    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(storyboard, f, indent=2, ensure_ascii=False)

    print(f'\nStoryboard salvo em "{out_path}"')
    print(f"Título: {storyboard['short_title']} ({storyboard['category_badge']})")
    print(f"Cenas: {len(storyboard['scenes'])} | Palavras: {final_words} | Duração estimada: ~{est_seconds}s")
    for s in storyboard['scenes']:
        ov = s['overlay']
        ov_desc = ov['type']
        if ov['type'] == 'figure':
            ov_desc += f" #{ov['fig_index']}"
        elif ov['type'] == 'stat_callout':
            ov_desc += f" ({ov.get('stat_value')})"
        print(f"  [{s['id']:02d}] ({s['role']}) bg=p{s['bg_page']} | overlay={ov_desc} | {len(s['narration'].split())}w")

    return storyboard


if __name__ == '__main__':
    generate_script()


