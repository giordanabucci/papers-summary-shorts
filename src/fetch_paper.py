import json
import os
import re
import shutil
from datetime import datetime
import arxiv
import pymupdf
import requests

os.makedirs('workspace/images', exist_ok=True)
os.makedirs('workspace/pages', exist_ok=True)
os.makedirs('output', exist_ok=True)

FIGURE_CAPTION_RE = re.compile(r'^(Figure|Fig\.)\s+\d+[:.\s]', re.IGNORECASE)


def _extract_vector_figures(page, page_num, start_idx, max_remaining, existing_count_on_page=0):
    """Detecta e recorta figuras vetoriais (TikZ/matplotlib PDF) acima de legendas 'Figure N:'."""
    if max_remaining <= 0 or existing_count_on_page > 0:
        return []

    page_rect = page.rect
    blocks = page.get_text('blocks')
    caption_rects = []
    for b in blocks:
        x0, y0, x1, y1, txt = b[0], b[1], b[2], b[3], (b[4] or '').strip()
        if FIGURE_CAPTION_RE.match(txt):
            caption_rects.append(pymupdf.Rect(x0, y0, x1, y1))

    if not caption_rects:
        return []

    drawings = [pymupdf.Rect(d['rect']) for d in page.get_drawings() if d.get('rect')]
    extracted = []

    for cap_rect in caption_rects:
        if len(extracted) >= max_remaining:
            break

        # Busca desenhos vetoriais acima da legenda dentro de uma janela vertical razoável
        search_top = max(page_rect.y0 + 20, cap_rect.y0 - page_rect.height * 0.55)
        search_band = pymupdf.Rect(
            max(page_rect.x0 + 10, cap_rect.x0 - 40),
            search_top,
            min(page_rect.x1 - 10, cap_rect.x1 + 40),
            cap_rect.y0 - 4,
        )

        matching = [
            r for r in drawings
            if r.intersects(search_band) and r.width < page_rect.width * 0.96 and r.height < page_rect.height * 0.85
        ]
        if not matching:
            continue

        union = matching[0]
        for r in matching[1:]:
            union = union | r

        # Expande levemente para não cortar rótulos de eixo ao redor do gráfico
        clip = pymupdf.Rect(
            max(page_rect.x0 + 8, union.x0 - 18),
            max(search_top, union.y0 - 16),
            min(page_rect.x1 - 8, union.x1 + 18),
            min(cap_rect.y0 - 2, union.y1 + 14),
        )
        if clip.width < 140 or clip.height < 85:
            continue

        pix = page.get_pixmap(clip=clip, dpi=220)
        if pix.width < 350 or pix.height < 200:
            continue

        fig_idx = start_idx + len(extracted)
        img_path = f'workspace/images/fig_{fig_idx}.png'
        pix.save(img_path)
        extracted.append({
            'index': fig_idx,
            'path': img_path,
            'page': page_num,
            'width': pix.width,
            'height': pix.height,
            'source': 'vector',
        })

    return extracted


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

        # Extrai figuras raster válidas (até 8, sem duplicar xref)
        raster_on_page = 0
        for img in page.get_images(full=True):
            xref = img[0]
            if xref in seen_xrefs or len(figures) >= 8:
                continue
            seen_xrefs.add(xref)
            base_image = doc.extract_image(xref)
            w, h = base_image['width'], base_image['height']
            if w >= 350 and h >= 200:
                img_ext = base_image['ext']
                fig_idx = len(figures)
                img_path = f'workspace/images/fig_{fig_idx}.{img_ext}'
                with open(img_path, 'wb') as f:
                    f.write(base_image['image'])
                figures.append({
                    'index': fig_idx,
                    'path': img_path,
                    'page': page_num,
                    'width': w,
                    'height': h,
                    'source': 'raster',
                })
                raster_on_page += 1

        # Fallback vetorial: captura diagramas/gráficos TikZ ou PDF vetoriais acima de 'Figure N:'
        if len(figures) < 8:
            vec_figs = _extract_vector_figures(
                page,
                page_num=page_num,
                start_idx=len(figures),
                max_remaining=8 - len(figures),
                existing_count_on_page=raster_on_page,
            )
            figures.extend(vec_figs)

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

