import argparse


def main():
    parser = argparse.ArgumentParser(
        description='MVP gerador de Shorts a partir de papers de Ciência da Computação (arXiv).'
    )
    parser.add_argument('--step', choices=['all', 'fetch', 'script', 'video'], default='all')
    parser.add_argument('--query', default='cat:cs.LG OR cat:cs.AI')
    parser.add_argument('--no-pause', action='store_true')
    parser.add_argument('--keep-workspace', action='store_true')
    args = parser.parse_args()

    if args.step in ('all', 'fetch'):
        from src.fetch_paper import fetch_latest_paper
        fetch_latest_paper(query=args.query)

    if args.step in ('all', 'script'):
        from src.generate_script import generate_script
        generate_script()
        if args.step == 'all' and not args.no_pause:
            input('\nRevise workspace/script.txt e pressione Enter para gerar o vídeo...')

    if args.step in ('all', 'video'):
        from src.build_video import build_final_video
        build_final_video(cleanup=not args.keep_workspace)


if __name__ == '__main__':
    main()
