import json
import os
import re
from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.generate_script import _call_gemini_with_retry, _sanitize_storyboard

# Extrai métricas numéricas (percentuais, frações 30/30, multiplicadores 3.2x, números falados)
_NUMERIC_PATTERNS = [
    re.compile(r'\b(\d+(?:\.\d+)?)\s*(%|percent\b)', re.IGNORECASE),
    re.compile(r'\b(\d+)\s*(?:/|out of)\s*(\d+)\b', re.IGNORECASE),
    re.compile(r'\b(\d+(?:\.\d+)?)\s*(?:x|times)\b', re.IGNORECASE),
    re.compile(r'\b(\d+\.\d+)\b'),
]

_PAGE_SPLIT_RE = re.compile(r'---\s*PAGE\s+(\d+)\s*---')


def extract_numeric_claims(text):
    """Extrai métricas normalizadas de um texto (ex.: '67.5%', '30/30', '3.2x', '0.960')."""
    if not text:
        return []

    found = []
    seen = set()

    def _add(norm_val, raw_num):
        if norm_val not in seen:
            seen.add(norm_val)
            found.append({'normalized': norm_val, 'number': raw_num})

    # 1. Percentuais
    for m in _NUMERIC_PATTERNS[0].finditer(text):
        num = m.group(1)
        _add(f'{num}%', num)

    # 2. Frações / razões (ex.: 30/30, 26 out of 27)
    for m in _NUMERIC_PATTERNS[1].finditer(text):
        a, b = m.group(1), m.group(2)
        _add(f'{a}/{b}', f'{a}/{b}')

    # 3. Multiplicadores (ex.: 3.2x, 10 times)
    for m in _NUMERIC_PATTERNS[2].finditer(text):
        num = m.group(1)
        _add(f'{num}x', num)

    # 4. Decimais isolados (ex.: 0.960, 0.84) não cobertos acima
    covered_nums = {c['number'] for c in found}
    for m in _NUMERIC_PATTERNS[3].finditer(text):
        num = m.group(1)
        if num not in covered_nums:
            _add(num, num)

    return found


def _split_paper_by_pages(paper_text):
    """Divide workspace/paper_meta.txt em mapa {page_num: text}."""
    parts = _PAGE_SPLIT_RE.split(paper_text or '')
    if len(parts) <= 1:
        return {0: paper_text or ''}
    pages = {}
    for i in range(1, len(parts), 2):
        p_num = int(parts[i])
        p_txt = parts[i + 1] if i + 1 < len(parts) else ''
        pages[p_num] = p_txt
    return pages


def _number_in_text(claim, text):
    """Verifica se a métrica aparece no texto do paper (suporta % / percent, 30/30 / 30 of 30)."""
    norm = claim['normalized']
    num = claim['number']
    if not text:
        return False

    if norm.endswith('%'):
        esc = re.escape(num)
        return bool(re.search(rf'\b{esc}\s*(?:%|percent\b)', text, re.IGNORECASE))
    if '/' in norm:
        a, b = norm.split('/', 1)
        return bool(
            re.search(rf'\b{re.escape(a)}\s*(?:/|out of|of)\s*{re.escape(b)}\b', text, re.IGNORECASE)
        )
    if norm.endswith('x'):
        esc = re.escape(num)
        return bool(re.search(rf'\b{esc}\s*(?:x|×|times|fold)\b', text, re.IGNORECASE))
    return bool(re.search(rf'\b{re.escape(num)}\b', text))


def check_numeric_grounding(storyboard, paper_text):
    """Camada 1 (determinística): cruza todos os números do storyboard contra o texto do PDF."""
    pages_map = _split_paper_by_pages(paper_text)
    verified = []
    unverified = []
    stat_mismatches = []

    for scene in storyboard.get('scenes', []):
        scene_id = scene.get('id')
        narration = scene.get('narration', '')
        overlay = scene.get('overlay') or {}

        texts_to_check = [narration]
        if overlay.get('type') == 'stat_callout':
            texts_to_check.append(f"{overlay.get('stat_value', '')} {overlay.get('stat_label', '')}")
        elif overlay.get('type') == 'concept_card':
            texts_to_check.extend(overlay.get('bullets') or [])

        combined = ' '.join(texts_to_check)
        claims = extract_numeric_claims(combined)

        for claim in claims:
            matched_pages = [p for p, ptxt in pages_map.items() if _number_in_text(claim, ptxt)]
            entry = {
                'scene_id': scene_id,
                'claim': claim['normalized'],
                'pages': matched_pages,
            }
            if matched_pages:
                verified.append(entry)
            else:
                unverified.append(entry)

        # Consistência entre stat_callout e narração da própria cena
        if overlay.get('type') == 'stat_callout' and overlay.get('stat_value'):
            stat_claims = extract_numeric_claims(str(overlay['stat_value']))
            if stat_claims:
                if not any(_number_in_text(sc, narration) for sc in stat_claims):
                    stat_mismatches.append({
                        'scene_id': scene_id,
                        'stat_value': overlay['stat_value'],
                        'reason': 'stat_callout value not explicitly mentioned in scene narration',
                    })

    return {
        'verified_claims': verified,
        'unverified_claims': unverified,
        'stat_mismatches': stat_mismatches,
    }


def apply_audit_fixes(storyboard, audit_result, manifest):
    """Aplica correções sugeridas pelo auditor no storyboard mantendo schema válido."""
    audits_by_id = {
        int(item['scene_id']): item
        for item in (audit_result.get('scenes') or [])
        if 'scene_id' in item
    }

    fixes_applied = 0
    for scene in storyboard.get('scenes', []):
        sid = int(scene['id'])
        aud = audits_by_id.get(sid)
        if not aud:
            continue

        verdict = str(aud.get('verdict', 'supported')).lower()
        if verdict != 'supported':
            corr_narr = (aud.get('corrected_narration') or '').strip()
            if corr_narr and corr_narr != scene.get('narration'):
                scene['narration'] = corr_narr
                fixes_applied += 1

            corr_ov = aud.get('corrected_overlay')
            if isinstance(corr_ov, dict) and corr_ov.get('type'):
                scene['overlay'] = corr_ov

    cleaned = _sanitize_storyboard(storyboard, manifest)
    return cleaned, fixes_applied


def export_factcheck_markdown(report_path, out_md_path):
    """Exporta um resumo legível em Markdown do relatório de fact-checking."""
    with open(report_path, 'r', encoding='utf-8') as f:
        report = json.load(f)

    pre = report.get('numeric_check_before') or {}
    post = report.get('numeric_check_after') or {}
    scenes = report.get('scene_audits') or []

    lines = [
        f"# Fact-Check Report — {report.get('paper_title', 'Research Paper')}",
        '',
        f"- **Fixes auto-applied**: {report.get('fixes_applied', 0)}",
        f"- **Verified numeric claims (final)**: {len(post.get('verified_claims', []))}",
        f"- **Unverified numeric claims (before -> after)**: "
        f"{len(pre.get('unverified_claims', []))} -> {len(post.get('unverified_claims', []))}",
        '',
        '## Scene-by-Scene Audit',
        '',
        '| Scene | Verdict | Source Page | Evidence / Notes |',
        '| :---: | :---: | :---: | :--- |',
    ]

    for sc in scenes:
        sid = sc.get('scene_id', '-')
        verdict = sc.get('verdict', 'supported')
        page = sc.get('source_page')
        page_str = f'p. {page}' if page is not None else '-'
        note = (sc.get('evidence_quote') or sc.get('issue') or '').replace('\n', ' ').replace('|', '/')[:160]
        lines.append(f'| {sid:02d} | `{verdict}` | {page_str} | {note} |')

    unv = post.get('unverified_claims') or []
    if unv:
        lines.extend(['', '## Remaining Unverified Numeric Claims', ''])
        for item in unv:
            lines.append(f"- Scene {item['scene_id']:02d}: `{item['claim']}`")

    os.makedirs(os.path.dirname(out_md_path) or '.', exist_ok=True)
    with open(out_md_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines).strip() + '\n')
    return out_md_path


def audit_and_fix_storyboard(
    storyboard_path='workspace/storyboard.json',
    meta_path='workspace/paper_meta.txt',
    manifest_path='workspace/assets_manifest.json',
    report_path='workspace/fact_check_report.json',
    model='gemini-2.5-flash',
    strict=False,
):
    """Executa fact-checking em 2 camadas (determinístico + LLM auditor) com auto-correção."""
    load_dotenv()
    api_key = (os.getenv('GEMINI_API_KEY') or '').strip()
    if not api_key:
        raise ValueError(
            'GEMINI_API_KEY não encontrada. Preencha a chave no arquivo .env antes de rodar.'
        )

    with open(storyboard_path, 'r', encoding='utf-8') as f:
        storyboard = json.load(f)
    with open(meta_path, 'r', encoding='utf-8') as f:
        paper_text = f.read()
    with open(manifest_path, 'r', encoding='utf-8') as f:
        manifest = json.load(f)

    # Camada 1: Verificação numérica determinística
    numeric_before = check_numeric_grounding(storyboard, paper_text)
    print(
        f"Fact-Check Camada 1: {len(numeric_before['verified_claims'])} métricas verificadas, "
        f"{len(numeric_before['unverified_claims'])} não encontradas no PDF."
    )

    # Camada 2: Auditoria semântica + auto-correção via Gemini
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(api_version='v1beta'),
    )

    audit_prompt = f"""You are a rigorous Computer Science peer reviewer and fact-checker auditing a video storyboard against the original arXiv paper.

Deterministic numeric check alerts (numbers in the storyboard that were NOT found literally in the extracted PDF text — check carefully whether they are hallucinated, rounded, or derived from a table/figure):
{json.dumps(numeric_before, indent=2, ensure_ascii=False)}

Your task:
1. Audit EVERY scene in the storyboard strictly against the paper text below.
2. For each scene, set `verdict` to:
   - `"supported"`: all technical claims and numbers accurately reflect the paper.
   - `"exaggerated"`: claim overgeneralizes a benchmark-specific or conditional result.
   - `"inaccurate"`: wrong number, wrong attribution, or distorted technical mechanism.
   - `"unsupported"`: claim or metric does not appear in the paper.
3. Provide a brief verbatim `evidence_quote` (max 25 words) and integer `source_page` (0-indexed from the `--- PAGE N ---` markers) supporting the scene.
4. If `verdict` is NOT `"supported"`, provide `corrected_narration` (keeping the exact same conversational tone, length, and spoken English style) and, if the overlay contains a wrong metric or inaccurate bullet, provide `corrected_overlay` matching the existing overlay schema. Otherwise set both to `null`.

Return ONLY valid JSON:
{{
  "scenes": [
    {{
      "scene_id": 1,
      "verdict": "supported | exaggerated | inaccurate | unsupported",
      "source_page": 0,
      "evidence_quote": "Short exact quote from the paper...",
      "issue": "Brief description of issue if not supported, else empty string",
      "corrected_narration": null,
      "corrected_overlay": null
    }}
  ]
}}

Storyboard to audit:
{json.dumps(storyboard, indent=2, ensure_ascii=False)}

Paper text:
{paper_text[:34_000]}
"""

    config = types.GenerateContentConfig(
        response_mime_type='application/json',
        temperature=0.1,
    )
    resp = _call_gemini_with_retry(client, model=model, contents=audit_prompt, config=config)
    audit_result = json.loads(resp.text)

    updated_storyboard, fixes_applied = apply_audit_fixes(storyboard, audit_result, manifest)
    numeric_after = check_numeric_grounding(updated_storyboard, paper_text)

    with open(storyboard_path, 'w', encoding='utf-8') as f:
        json.dump(updated_storyboard, f, indent=2, ensure_ascii=False)

    report = {
        'paper_title': manifest.get('title', ''),
        'arxiv_id': manifest.get('arxiv_id', ''),
        'fixes_applied': fixes_applied,
        'numeric_check_before': numeric_before,
        'numeric_check_after': numeric_after,
        'scene_audits': audit_result.get('scenes', []),
    }
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    flagged = [
        s for s in report['scene_audits']
        if str(s.get('verdict', 'supported')).lower() != 'supported'
    ]
    print(
        f"Fact-Check Camada 2 concluída: {len(flagged)} cena(s) sinalizada(s), "
        f"{fixes_applied} auto-correção(ões) aplicada(s)."
    )
    print(f'Relatório salvo em "{report_path}"')

    if strict and numeric_after['unverified_claims']:
        unresolved = [f"Scene {c['scene_id']}: {c['claim']}" for c in numeric_after['unverified_claims']]
        raise RuntimeError(
            'Modo --strict-factcheck ativado e ainda restam métricas não verificadas no PDF: '
            + ', '.join(unresolved)
        )

    return report


if __name__ == '__main__':
    audit_and_fix_storyboard()
