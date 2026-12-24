import argparse


def main():
    parser = argparse.ArgumentParser(
        description='Gerador de YouTube Shorts técnicos a partir de papers de IA/ML (v5.0).'
    )
    parser.add_argument(
        '--step',
        choices=['all', 'fetch', 'script', 'verify', 'video'],
        default='all',
        help='Etapa a executar (padrão: all).',
    )
    parser.add_argument(
        '--track',
        choices=['auto', 'daily_hot', 'recent_5y', 'classic_impact'],
        default='auto',
        help='Trilha de curadoria IA/ML (padrão: auto — rotaciona as 3 trilhas sem repetir papers).',
    )
    parser.add_argument(
        '--arxiv',
        default=None,
        help='ID ou URL específico do arXiv (ex.: 2402.08954 ou https://arxiv.org/abs/2402.08954).',
    )
    parser.add_argument(
        '--pdf',
        default=None,
        help='Caminho de um PDF local para resumir.',
    )
    parser.add_argument(
        '--query',
        default=None,
        help='Consulta manual no arXiv (modo legado; sobrescreve --track).',
    )
    parser.add_argument(
        '--history',
        action='store_true',
        help='Exibe o histórico de papers registrados no SQLite e sai.',
    )
    parser.add_argument(
        '--buffer-status',
        action='store_true',
        help='Exibe o status da fila/buffer de vídeos prontos e configuração de escala.',
    )
    parser.add_argument(
        '--fill-buffer',
        action='store_true',
        help='Preenche o buffer em output/ready_queue/ até o alvo configurado em config/pipeline.json (com retry).',
    )
    parser.add_argument(
        '--max-videos',
        type=int,
        default=None,
        help='Limita quantos vídeos gerar nesta execução de --fill-buffer.',
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Simula --fill-buffer mostrando qual paper seria selecionado sem gerar vídeo.',
    )
    parser.add_argument(
        '--voice',
        default='am_michael',
        help='Voz do Kokoro-82M (padrão: am_michael; ex.: am_fenrir, am_adam, af_heart).',
    )
    parser.add_argument(
        '--speed',
        type=float,
        default=1.22,
        help='Velocidade da narração no Kokoro-82M (padrão: 1.22).',
    )
    parser.add_argument(
        '--bgm',
        default='auto',
        help='Música de fundo: "auto" (usa assets/bgm.mp3 ou pad ambiente), caminho de arquivo, ou "none".',
    )
    parser.add_argument(
        '--no-sfx',
        action='store_true',
        help='Desativa os efeitos sonoros discretos na entrada de cards.',
    )
    parser.add_argument(
        '--output',
        default=None,
        help='Caminho opcional para o MP4 final (padrão: output/<arxiv_id>_<slug>.mp4).',
    )
    parser.add_argument(
        '--skip-factcheck',
        action='store_true',
        help='Pula a etapa automática de fact-checking no modo --step all.',
    )
    parser.add_argument(
        '--strict-factcheck',
        action='store_true',
        help='Aborta o pipeline se ainda restarem métricas não verificadas após auto-correção.',
    )
    parser.add_argument(
        '--no-pause',
        action='store_true',
        help='Não pausa para revisão manual do storyboard antes de gerar o vídeo.',
    )
    parser.add_argument(
        '--keep-workspace',
        action='store_true',
        help='Mantém os arquivos temporários em workspace/ após gerar o vídeo.',
    )
    args = parser.parse_args()

    if args.buffer_status:
        from src.orchestrator import print_buffer_status
        print_buffer_status()
        return

    if args.fill_buffer:
        from src.orchestrator import fill_buffer
        res = fill_buffer(max_to_generate=args.max_videos, dry_run=args.dry_run)
        print(
            f"Buffer concluído: {res['ready_before']} -> {res['ready_after']}/{res['buffer_target']} "
            f"| gerados={len(res['generated'])} | falhas={len(res['failed_slots'])}"
        )
        return

    if args.history:
        from src.history_db import HistoryDB
        rows = HistoryDB().list_papers(limit=30)
        if not rows:
            print('Nenhum paper registrado no histórico ainda (data/papers_history.db).')
        else:
            for r in rows:
                print(
                    f"[{r['id']:03d}] {r['status']:10s} | {r['track'] or '-':14s} | "
                    f"{r['canonical_arxiv_id'] or 'local':12s} | {r['published_year'] or '-'} | {r['title']}"
                )
        return

    if args.step in ('all', 'fetch'):
        from src.fetch_paper import (
            fetch_curated_paper,
            fetch_latest_paper,
            fetch_local_pdf,
            fetch_paper_by_arxiv_id,
        )
        print('=== 1/4 Selecionando e baixando artigo ===')
        if args.pdf:
            fetch_local_pdf(args.pdf)
        elif args.arxiv:
            fetch_paper_by_arxiv_id(args.arxiv)
        elif args.query:
            fetch_latest_paper(query=args.query)
        else:
            fetch_curated_paper(track=args.track)

    if args.step in ('all', 'script'):
        from src.generate_script import generate_script
        print('=== 2/4 Gerando storyboard multimodal com Gemini ===')
        generate_script()

    if args.step == 'verify' or (args.step == 'all' and not args.skip_factcheck):
        from src.fact_check import audit_and_fix_storyboard
        print('=== 3/4 Executando Fact-Checking (Camada 1 numérica + Camada 2 auditoria) ===')
        audit_and_fix_storyboard(strict=args.strict_factcheck)

    if args.step == 'all' and not args.no_pause:
        input('\nRevise workspace/storyboard.json (e workspace/fact_check_report.json) e pressione Enter para gerar o vídeo...')

    if args.step in ('all', 'video'):
        from src.build_video import build_final_video
        print('=== 4/4 Gerando narração Kokoro-82M, legendas dinâmicas e vídeo final ===')
        build_final_video(
            final_video=args.output,
            voice=args.voice,
            speed=args.speed,
            bgm=args.bgm,
            enable_sfx=not args.no_sfx,
            cleanup=not args.keep_workspace,
        )


if __name__ == '__main__':
    main()
