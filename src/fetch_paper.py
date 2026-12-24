import json
import os
import re
import shutil
from datetime import datetime
import arxiv
import numpy as np
import pymupdf
import requests
from PIL import Image

os.makedirs('workspace/images', exist_ok=True)
os.makedirs('workspace/pages', exist_ok=True)
os.makedirs('output', exist_ok=True)

FIGURE_CAPTION_RE = re.compile(r'(?m)^\s*(Figure|Fig\.)\s+\d+[:.\s]', re.IGNORECASE)


def _is_meaningful_figure(img_path):
    """Rejeita borrões uniformes, colorbars estreitas e máscaras quase vazias."""
    try:
        with Image.open(img_path) as raw:
            rgb = raw.convert('RGB')
            w, h = rgb.size
            if w < 350 or h < 200:
                return False
            aspect = max(w / float(h), h / float(w))
            if aspect > 3.0:
                return False
            arr = np.asarray(rgb, dtype=np.float32)
            # Rejeita imagens quase uniformes (ex.: sombras/gradientes/máscaras de PDF)
            if float(arr.std()) < 22.0:
                return False
            non_white = float(((arr < 242).any(axis=2)).mean())
            if non_white < 0.04:
                return False
            return True
    except Exception:
        return False


def _extract_caption_figures(page, page_num, start_idx, max_remaining):
    """Recorta figuras completas (vetoriais + raster + rótulos) diretamente da página renderizada."""
    if max_remaining <= 0:
        return []

    page_rect = page.rect
    blocks = page.get_text('blocks')
    caption_entries = []
    for b in blocks:
        x0, y0, x1, y1, txt = b[0], b[1], b[2], b[3], (b[4] or '').strip()
        if FIGURE_CAPTION_RE.search(txt):
            clean_cap = re.sub(r'\s+', ' ', txt)[:180]
            caption_entries.append((pymupdf.Rect(x0, y0, x1, y1), clean_cap))

    # Coleta bounding boxes de desenhos vetoriais e imagens posicionadas na página (em pontos PDF)
    visual_rects = [pymupdf.Rect(d['rect']) for d in page.get_drawings() if d.get('rect')]
    large_image_bboxes = []
    for info in page.get_image_info():
        if info.get('bbox'):
            r = pymupdf.Rect(info['bbox'])
            visual_rects.append(r)
            # Apenas imagens fisicamente grandes na página (>= 180x110 pt), ignorando ícones decorativos
            if r.width >= 180 and r.height >= 110:
                large_image_bboxes.append(r)

    extracted = []
    used_clips = []

    for cap_rect, cap_text in caption_entries:
        if len(extracted) >= max_remaining:
            break

        # Em papers de 2 colunas, figuras de topo frequentemente ocupam a largura toda mesmo se a legenda quebrar
        is_right_col = cap_rect.x0 > page_rect.width * 0.45
        is_left_narrow = (cap_rect.x1 < page_rect.width * 0.55) and (cap_rect.y0 > page_rect.height * 0.45)
        if is_right_col:
            band_x0, band_x1 = max(page_rect.x0 + 12, cap_rect.x0 - 20), page_rect.x1 - 14
        elif is_left_narrow:
            band_x0, band_x1 = page_rect.x0 + 14, min(page_rect.x1 - 12, cap_rect.x1 + 20)
        else:
            band_x0, band_x1 = page_rect.x0 + 16, page_rect.x1 - 16

        search_top = max(page_rect.y0 + 24, cap_rect.y0 - page_rect.height * 0.52)
        search_band = pymupdf.Rect(band_x0, search_top, band_x1, cap_rect.y0 - 4)

        matching = [
            r for r in visual_rects
            if r.intersects(search_band)
            and r.width >= 12
            and r.height >= 12
            and r.width < page_rect.width * 0.96
            and r.height < page_rect.height * 0.75
        ]
        if not matching:
            continue

        union = matching[0]
        for r in matching[1:]:
            union = union | r

        clip = pymupdf.Rect(
            max(band_x0, union.x0 - 18),
            max(search_top, union.y0 - 18),
            min(band_x1, union.x1 + 18),
            min(cap_rect.y0 - 2, union.y1 + 14),
        )
        if clip.width < 160 or clip.height < 100:
            continue

        pix = page.get_pixmap(clip=clip, dpi=220)
        fig_idx = start_idx + len(extracted)
        img_path = f'workspace/images/fig_{fig_idx}.png'
        pix.save(img_path)

        if not _is_meaningful_figure(img_path):
            os.remove(img_path)
            continue

        used_clips.append(clip)
        extracted.append({
            'index': fig_idx,
            'path': img_path,
            'page': page_num,
            'width': pix.width,
            'height': pix.height,
            'source': 'page_crop',
            'caption': cap_text,
        })

    # Fallback: recorta imagens fisicamente grandes na página (>= 180x110 pt) ainda não cobertas
    for bbox in large_image_bboxes:
        if len(extracted) >= max_remaining:
            break
        if any(bbox.intersects(u) for u in used_clips):
            continue
        clip = pymupdf.Rect(
            max(page_rect.x0 + 8, bbox.x0 - 10),
            max(page_rect.y0 + 8, bbox.y0 - 10),
            min(page_rect.x1 - 8, bbox.x1 + 10),
            min(page_rect.y1 - 8, bbox.y1 + 10),
        )
        pix = page.get_pixmap(clip=clip, dpi=220)
        fig_idx = start_idx + len(extracted)
        img_path = f'workspace/images/fig_{fig_idx}.png'
        pix.save(img_path)
        if not _is_meaningful_figure(img_path):
            os.remove(img_path)
            continue
        used_clips.append(clip)
        extracted.append({
            'index': fig_idx,
            'path': img_path,
            'page': page_num,
            'width': pix.width,
            'height': pix.height,
            'source': 'page_crop',
            'caption': '',
        })

    return extracted


# Alias para compatibilidade com testes existentes
def _extract_vector_figures(page, page_num, start_idx, max_remaining, existing_count_on_page=0):
    if existing_count_on_page > 0:
        return []
    return _extract_caption_figures(page, page_num, start_idx, max_remaining)


def fetch_latest_paper(query='cat:cs.LG OR cat:cs.AI', max_results=1):
    os.makedirs('workspace', exist_ok=True)
    os.makedirs('output', exist_ok=True)

    client = arxiv.Client(page_size=5, delay_seconds=5.0, num_retries=3)
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.SubmittedDate
    )
    paper = next(client.results(search))

    pdf_url = paper.pdf_url or f'https://arxiv.org/pdf/{paper.get_short_id()}.pdf'
    pdf_path = os.path.join('workspace', 'paper.pdf')
    resp = requests.get(pdf_url, timeout=60)
    resp.raise_for_status()
    with open(pdf_path, 'wb') as f:
        f.write(resp.content)

    # Só limpa assets antigos depois que o novo PDF foi baixado com sucesso
    for folder in ('workspace/images', 'workspace/pages'):
        if os.path.exists(folder):
            shutil.rmtree(folder)
        os.makedirs(folder, exist_ok=True)

    doc = pymupdf.open(pdf_path)
    full_text = ''
    pages = []
    figures = []
    seen_xrefs = set()

    max_text_pages = min(16, len(doc))
    max_render_pages = min(10, len(doc))

    for page_num in range(max_text_pages):
        page = doc[page_num]
        full_text += f'\n--- PAGE {page_num} ---\n' + page.get_text('text') + '\n'

        # Renderiza páginas do PDF para camada de fundo deslizante
        if page_num < max_render_pages:
            pix = page.get_pixmap(dpi=150)
            page_path = f'workspace/pages/page_{page_num:02d}.png'
            pix.save(page_path)
            pages.append(page_path)

        # Extrai figuras completas recortadas diretamente da página renderizada (220 DPI),
        # evitando máscaras/smasks quebradas, ícones minúsculos e colorbars soltas.
        if len(figures) < 8:
            cap_figs = _extract_caption_figures(
                page,
                page_num=page_num,
                start_idx=len(figures),
                max_remaining=8 - len(figures),
            )
            figures.extend(cap_figs)

    doc.close()

    primary_cat = getattr(paper, 'primary_category', None) or 'cs.AI'
    published = getattr(paper, 'published', None)
    published_year = published.year if published else datetime.now().year
    arxiv_id = paper.get_short_id()
    authors = [getattr(a, 'name', str(a)) for a in (getattr(paper, 'authors', None) or [])[:5]]

    manifest = {
        'arxiv_id': arxiv_id,
        'title': paper.title.strip().replace('\n', ' '),
        'published_year': published_year,
        'authors': authors,
        'url': paper.entry_id,
        'primary_category': primary_cat,
        'pages': pages,
        'figures': figures,
    }

    with open('workspace/assets_manifest.json', 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    with open('workspace/paper_meta.txt', 'w', encoding='utf-8') as f:
        f.write(
            f"TITLE: {manifest['title']}\n"
            f"CATEGORY: {primary_cat}\n"
            f"URL: {paper.entry_id}\n\n"
            f"{full_text}"
        )

    print(f"Artigo baixado: {manifest['title']}")
    print(f"Páginas renderizadas: {len(pages)} | Figuras extraídas: {len(figures)}")
    return manifest


if __name__ == '__main__':
    fetch_latest_paper()

