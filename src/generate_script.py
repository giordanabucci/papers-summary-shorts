import json
import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image


FALLBACK_MODELS = ['gemini-2.5-flash', 'gemini-2.5-flash-lite', 'gemini-2.0-flash']


def _call_gemini_with_retry(client, model, contents, config, retries=3, base_delay=3.0):
    models_to_try = [model] + [m for m in FALLBACK_MODELS if m != model]
    last_err = None
    for m in models_to_try:
        for attempt in range(retries):
            try:
                return client.models.generate_content(model=m, contents=contents, config=config)
            except Exception as err:
                last_err = err
                err_str = str(err)
                if '503' in err_str or 'UNAVAILABLE' in err_str or '429' in err_str:
                    if attempt + 1 < retries:
                        wait = base_delay * (attempt + 1)
                        print(f'{m} indisponível (tentativa {attempt + 1}/{retries}). Aguardando {wait:.0f}s...')
                        time.sleep(wait)
                    else:
                        print(f'{m} indisponível após {retries} tentativas; tentando próximo modelo...')
                elif '404' in err_str or 'NOT_FOUND' in err_str:
                    break
                else:
                    raise
    raise last_err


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

    storyboard['paper_title'] = manifest.get('title', 'Research Paper').strip()
    storyboard['published_year'] = manifest.get('published_year') or 2026

    post_meta = storyboard.get('post_metadata') or {}
    if not isinstance(post_meta, dict):
        post_meta = {}
    storyboard['post_metadata'] = {
        'youtube_title': (post_meta.get('youtube_title') or storyboard['paper_title'])[:95],
        'youtube_description': (post_meta.get('youtube_description') or '').strip(),
        'hashtags': [
            str(tag).strip() for tag in (post_meta.get('hashtags') or ['#AI', '#MachineLearning', '#arXiv', '#ComputerScience'])
            if str(tag).strip()
        ],
    }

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
        elif ov_type == 'concept_card':
            bullets = [str(b).strip() for b in (overlay.get('bullets') or []) if str(b).strip()][:3]
            if not overlay.get('title') or not bullets:
                overlay = {'type': 'none'}
            else:
                overlay = {
                    'type': 'concept_card',
                    'title': str(overlay['title']).strip(),
                    'bullets': bullets,
                }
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
    min_words=280,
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

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(api_version='v1beta'),
    )
    fig_thumbs = _load_figure_thumbnails(manifest.get('figures', []))

    num_pages = len(manifest.get('pages', []))
    fig_summary = '\n'.join(
        f"- Figure {f['index']}: from page {f['page']} ({f['width']}x{f['height']}px)"
        + (f" — {f['caption']}" if f.get('caption') else '')
        for f in manifest.get('figures', [])
    ) or '(No figures extracted — use concept_card, stat_callout, or none overlays.)'

    instructions = f"""You are a technical video director and scriptwriter creating an engaging, fast-paced vertical YouTube Short (~2 minutes to 2 minutes 30 seconds long at 1.15x speaking speed) explaining a Computer Science research paper.

Target length: **310 to 380 words total** across **9 to 12 scenes** (minimum 290 words so the spoken narration lasts around 2m00s to 2m30s at ~175 WPM).

Available visual assets:
- Background PDF pages: 0 to {max(0, num_pages - 1)} (shown scrolling slowly in the background)
- Extracted figures (thumbnails attached below):
{fig_summary}

Strict rules:
1. Write the narration in natural, energetic, conversational **English** — clear and technically accurate without sounding like an academic abstract.
2. Structure the narrative arc across 9 to 12 scenes:
   - Scene 1 (`hook`): Immediate punchy hook about the real problem or surprising result.
   - Scenes 2-3 (`problem` / `gap`): Why existing approaches fail or hit a bottleneck.
   - Scenes 4-7 (`method` / `architecture`): Step-by-step intuition of the paper's method.
   - Scenes 8-9 (`result`): Real benchmark numbers and metrics strictly from the paper (NEVER invent numbers).
   - Final scene (`limitation` / `takeaway`): Practical implication or sharp closing question.
3. **Visual-speech alignment (keep the screen alive!)**:
   - Inspect the attached figure thumbnails carefully. Pick `overlay.type = "figure"` when the figure is visually clear, informative, and directly matches THAT scene. Ignore tiny logos, decorative icons, or illegible tables.
   - Use `overlay.type = "stat_callout"` (`stat_value` + `stat_label`) for standout quantitative results.
   - Use `overlay.type = "concept_card"` (`title` + 2 to 3 crisp `bullets`, max 6 words per bullet) on explanatory scenes without a figure so the viewer always has a visual anchor! **CRITICAL for sync**: write the bullets in the **exact chronological order** they are spoken in `narration`, reusing at least 1-2 distinctive keywords from `narration` in each bullet so progressive reveals sync precisely with speech.
   - Reserve `overlay.type = "none"` for only 1 or 2 scenes (e.g., the opening hook or closing takeaway) so the scrolling paper page breathes without feeling empty.
   - Vary `bg_page` across scenes to match the section of the paper being discussed.
4. **Emphasis phrases**: For each scene, list 1 to 3 short exact phrases (2-4 words each, verbatim from `narration`) that deserve enlarged, high-impact subtitle styling.
5. In `narration`, write clean spoken English only — no stage directions, no brackets, no emojis, no markdown. Spell out symbols so TTS reads them naturally (e.g., "18.4 percent", "3.2 times faster").

Return ONLY valid JSON matching this exact schema:
{{
  "post_metadata": {{
    "youtube_title": "Catchy YouTube Shorts title (max 85 chars)",
    "youtube_description": "2-3 sentence summary of the paper for the YouTube description.",
    "hashtags": ["#AI", "#MachineLearning", "#arXiv", "#ComputerScience", "#Shorts"]
  }},
  "scenes": [
    {{
      "id": 1,
      "role": "hook",
      "narration": "Spoken English narration for this scene...",
      "bg_page": 0,
      "overlay": {{
        "type": "figure | stat_callout | concept_card | none",
        "fig_index": 0,
        "caption": "Short 3-6 word figure label (if type=figure)",
        "stat_value": "+18.4% (if type=stat_callout)",
        "stat_label": "Short metric description (if type=stat_callout)",
        "title": "Short card heading (if type=concept_card)",
        "bullets": ["Crisp point 1", "Crisp point 2"]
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

    response = _call_gemini_with_retry(client, model=model, contents=contents, config=config)
    storyboard = json.loads(response.text)

    # Garante duração na faixa de ~2m00s+ a 1.15x
    word_count = _count_words(storyboard)
    if word_count < min_words:
        print(f'Roteiro veio curto ({word_count} palavras). Expandindo para 310-370 palavras...')
        expand_prompt = (
            f'The storyboard below only has {word_count} words, which is too short at 1.15x speed. '
            f'Expand the technical explanations and results across the scenes to reach 320 to 375 words total, '
            f'keeping the exact same JSON schema, valid page/figure indices, and factual accuracy from the paper.\n\n'
            f'Current JSON:\n{json.dumps(storyboard, ensure_ascii=False)}'
        )
        retry_resp = _call_gemini_with_retry(
            client, model=model, contents=[instructions, expand_prompt], config=config
        )
        storyboard = json.loads(retry_resp.text)

    storyboard = _sanitize_storyboard(storyboard, manifest)
    final_words = _count_words(storyboard)
    est_seconds = int(final_words / 2.85)  # ~171 WPM a 1.15x

    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(storyboard, f, indent=2, ensure_ascii=False)

    print(f'\nStoryboard salvo em "{out_path}"')
    print(f"Artigo: {storyboard['paper_title']} (arXiv • {storyboard['published_year']})")
    print(f"Cenas: {len(storyboard['scenes'])} | Palavras: {final_words} | Duração estimada: ~{est_seconds}s")
    for s in storyboard['scenes']:
        ov = s['overlay']
        ov_desc = ov['type']
        if ov['type'] == 'figure':
            ov_desc += f" #{ov['fig_index']}"
        elif ov['type'] == 'stat_callout':
            ov_desc += f" ({ov.get('stat_value')})"
        elif ov['type'] == 'concept_card':
            ov_desc += f" ({ov.get('title')})"
        print(f"  [{s['id']:02d}] ({s['role']}) bg=p{s['bg_page']} | overlay={ov_desc} | {len(s['narration'].split())}w")

    return storyboard


if __name__ == '__main__':
    generate_script()


