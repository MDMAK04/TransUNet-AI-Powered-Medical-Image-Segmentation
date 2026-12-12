"""Local Gradio demo: select a Synapse test case and run real 2D inference."""
import argparse
from pathlib import Path
import time

import gradio as gr
import torch

from inference import (ORGANS, PALETTE, find_cases, volume_shape, read_slice,
                       load_model, predict_slice, grayscale_rgb, overlay, slice_dice)

ROOT = Path(__file__).resolve().parents[1]


def build_app(model, size, device, cases):
    names = sorted(cases)
    first = 'case0022' if 'case0022' in cases else names[0]
    depth = volume_shape(cases[first])[0]

    def select_case(case):
        n = volume_shape(cases[case])[0]
        return gr.Slider(minimum=0, maximum=n-1, step=1, value=n//2, interactive=True)

    def preview(case, index):
        image, gt = read_slice(cases[case], index)
        return (grayscale_rgb(image), PALETTE[gt], None, None, [],
                f'**{case} — coupe {int(index)}.** Clique sur Segmenter pour lancer le modèle.')

    def segment(case, index):
        try:
            image, gt = read_slice(cases[case], index)
            pred, duration = predict_slice(model, image, device, size)
            rgb = grayscale_rgb(image)
            rows, mean = slice_dice(pred, gt)
            score = 'N/A (aucun organe présent ou prédit)' if mean is None else f'{mean:.2f}%'
            note = (f'### Dice moyen de la coupe : {score}\n'
                    f'**{case} | Coupe {int(index)} | Inférence : {duration:.2f} s | {device}**\n\n'
                    'Dice 2D sur les organes présents ou prédits. '
                    'Ce score ne correspond pas au Dice 3D du volume ni au 77,10% global.')
            return rgb, PALETTE[gt], PALETTE[pred], overlay(rgb, pred), rows, note
        except Exception as exc:
            raise gr.Error(f'Inference failed: {exc}') from exc

    legend = '<div style="display:flex;flex-wrap:wrap;gap:12px">' + ''.join(
        f'<span><span style="display:inline-block;width:13px;height:13px;border:1px solid #999;background:rgb({r},{g},{b})"></span> {name}</span>'
        for name,(r,g,b) in zip(ORGANS[1:], PALETTE[1:].tolist())) + '</div>'

    with gr.Blocks(title='TransUNet | Synapse Demo') as app:
        gr.Markdown('# TransUNet — Multi-organ medical image segmentation\n'
                    'Démonstration académique | R50-ViT-B/16 | 150 epochs sur Synapse\n\n'
                    '**Usage de recherche uniquement — pas de diagnostic clinique.**')
        with gr.Row():
            case = gr.Dropdown(choices=names, value=first, label='Patient', interactive=True)
            index = gr.Slider(0, depth-1, value=depth//2, step=1, label='Coupe (index à partir de 0)', interactive=True)
            button = gr.Button('Segmenter', variant='primary')
        gr.HTML(legend)
        with gr.Row():
            ct = gr.Image(label='CT original', interactive=False, type='numpy')
            gt = gr.Image(label='Ground Truth', interactive=False, type='numpy')
        with gr.Row():
            pred = gr.Image(label='Prédiction TransUNet', interactive=False, type='numpy')
            over = gr.Image(label='Overlay', interactive=False, type='numpy')
        status = gr.Markdown()
        table = gr.Dataframe(headers=['Organ', 'Dice 2D', 'Status'], datatype=['str']*3,
                             interactive=False, label='Dice par organe — coupe sélectionnée')
        outputs = [ct, gt, pred, over, table, status]
        # Clear any previous prediction when the user changes the slice or patient.
        case.change(select_case, case, index, concurrency_id='demo', concurrency_limit=1).then(
            preview, [case, index], outputs, concurrency_id='demo', concurrency_limit=1)
        index.release(preview, [case, index], outputs, concurrency_id='demo', concurrency_limit=1)
        button.click(segment, [case, index], outputs, concurrency_id='demo', concurrency_limit=1)
        app.load(preview, [case, index], outputs, concurrency_id='demo', concurrency_limit=1)
        gr.Markdown('**Résultats de référence (évaluation 3D séparée) :** '
                    'article 77,48 % ; reproduction 77,10 % ; Dice corrigé 76,06 %. '
                    'Les résultats de cette démo sont calculés à la demande sur une seule coupe.')
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT/'src')
    parser.add_argument('--weights', type=Path, default=ROOT/'weights/transunet_synapse.pth')
    parser.add_argument('--config', type=Path, default=ROOT/'weights/config.json')
    parser.add_argument('--data', type=Path, default=ROOT/'data/test_vol_h5')
    parser.add_argument('--device', choices=['auto','cpu','cuda'], default='auto')
    parser.add_argument('--port', type=int, default=7860)
    args = parser.parse_args()
    device = torch.device('cuda:0' if args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available()) else 'cpu')
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable; use --device cpu')
    cases = find_cases(args.data)
    model, size = load_model(args.source, args.weights, args.config, device)
    app = build_app(model, size, device, cases)
    app.queue(default_concurrency_limit=1).launch(server_name='127.0.0.1', server_port=args.port,
                                                   share=False, inbrowser=True)


if __name__ == '__main__':
    main()
