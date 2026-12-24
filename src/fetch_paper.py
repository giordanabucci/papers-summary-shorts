import json
import os
import shutil
from datetime import datetime
import arxiv
import pymupdf
import requests

os.makedirs('workspace/images', exist_ok=True)
os.makedirs('workspace/pages', exist_ok=True)
os.makedirs('output', exist_ok=True)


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
                })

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

