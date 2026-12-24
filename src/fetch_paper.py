import os
import shutil
import arxiv
import pymupdf
import requests

os.makedirs('workspace/images', exist_ok=True)
os.makedirs('output', exist_ok=True)


def fetch_latest_paper(query='cat:cs.LG OR cat:cs.AI', max_results=1):
    if os.path.exists('workspace/images'):
        shutil.rmtree('workspace/images')
    os.makedirs('workspace/images', exist_ok=True)
    os.makedirs('output', exist_ok=True)

    client = arxiv.Client()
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

    doc = pymupdf.open(pdf_path)
    full_text = ''
    img_count = 0

    for page_num in range(min(12, len(doc))):
        page = doc[page_num]
        full_text += page.get_text('text') + '\n'

        for img in page.get_images(full=True):
            xref = img[0]
            base_image = doc.extract_image(xref)
            if base_image['width'] > 400 and base_image['height'] > 250 and img_count < 4:
                img_ext = base_image['ext']
                img_path = f'workspace/images/fig_{img_count}.{img_ext}'
                with open(img_path, 'wb') as f:
                    f.write(base_image['image'])
                img_count += 1

    if img_count == 0:
        for page_num in range(min(4, len(doc))):
            pix = doc[page_num].get_pixmap(dpi=150)
            img_path = f'workspace/images/page_{page_num}.png'
            pix.save(img_path)
            img_count += 1

    doc.close()

    with open('workspace/paper_meta.txt', 'w', encoding='utf-8') as f:
        f.write(f'TITLE: {paper.title}\nURL: {paper.entry_id}\n\n{full_text}')

    print(f'Artigo baixado: {paper.title}')
    print(f'Figuras extraídas: {img_count}')
    return {'title': paper.title, 'url': paper.entry_id, 'images': img_count}


if __name__ == '__main__':
    fetch_latest_paper()
