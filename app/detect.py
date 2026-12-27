"""Compare local AI-text classifiers on English prose, without uploading text."""
import argparse
import gc
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
MODELS = {'desklib': ('Desklib Academic v1.01', ROOT / 'models' / 'desklib'),
          'tropa': ('tropa-mini', ROOT / 'models' / 'tropa')}
MAX_TOKENS = 768


def score_documents(texts, model_path, kind):
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch
    from torch import nn
    from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedModel

    class PooledDetector(PreTrainedModel):
        config_class = AutoConfig

        def __init__(self, config):
            super().__init__(config)
            self.model = AutoModel.from_config(config)
            self.classifier = nn.Linear(config.hidden_size, getattr(config, 'detector_num_labels', 1))
            self.post_init()

        def forward(self, input_ids, attention_mask):
            hidden = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
            return self.classifier((hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1))

    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model, info = PooledDetector.from_pretrained(model_path, local_files_only=True,
                                                use_safetensors=True, output_loading_info=True)
    if any(info.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
        raise RuntimeError(f'Checkpoint did not load cleanly: {info}')
    model.eval()
    documents = []
    with torch.inference_mode():
        for text in texts:
            enc = tokenizer(text, truncation=True, max_length=MAX_TOKENS, return_overflowing_tokens=True,
                            return_special_tokens_mask=True)
            scores = []
            for ids, mask, special in zip(enc['input_ids'], enc['attention_mask'], enc['special_tokens_mask']):
                logits = model(input_ids=torch.tensor([ids]), attention_mask=torch.tensor([mask]))[0]
                if kind == 'tropa':
                    classes = logits.softmax(dim=0).tolist()
                    if len(classes) != 4:
                        raise RuntimeError('Expected four tropa-mini classes.')
                    score = 1.0 - classes[0]
                else:
                    classes = None
                    score = logits.sigmoid().item()
                scores.append((score, len(ids) - sum(special), classes))
            documents.append(scores)
    return documents


def score_passages(text, model_path, kind):
    return score_documents([text], model_path, kind)[0]


def report(kind, scores):
    total = sum(tokens for _, tokens, _ in scores)
    if total == 0:
        raise ValueError('Tokenizer produced no content.')
    print(f'\n{MODELS[kind][0]} (local)')
    for index, (score, tokens, _) in enumerate(scores, 1):
        print(f'  Passage {index}/{len(scores)}: {score:.4f} out of 1 ({tokens} content tokens)')
    mean = sum(score * tokens for score, tokens, _ in scores) / total
    print(f'  AI score: {mean:.4f} out of 1 (token-weighted, {total} content tokens scored)')
    if kind == 'tropa':
        labels = ('Human', 'Raw AI', 'AI-edited', 'Humanized')
        summary = [sum(tokens * classes[i] for _, tokens, classes in scores) / total
                   for i in range(len(labels))]
        print('  Class scores: ' + ' | '.join(f'{label}: {value:.4f}'
                                                for label, value in zip(labels, summary)))


def read_paste():
    print('Local AI text detector — Desklib Academic + tropa-mini')
    print('Paste or type your English text. Type .done on its own line and press Return.', flush=True)
    lines = []
    for line in sys.stdin:
        if line.rstrip('\r\n') == '.done':
            return ''.join(lines)
        lines.append(line)
    raise ValueError('Input ended before .done.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', type=Path, nargs='?', help='UTF-8 text file; omit to read stdin')
    parser.add_argument('--paste', action='store_true', help='interactive multiline input ending with .done')
    parser.add_argument('--model', choices=['both', *MODELS], default='both')
    args = parser.parse_args()
    if args.paste and args.file:
        parser.error('use a file or --paste, not both')
    try:
        if args.file:
            text = args.file.read_text(encoding='utf-8-sig').strip()
        else:
            text = (read_paste() if args.paste else sys.stdin.read()).strip()
    except (OSError, ValueError) as exc:
        print(f'Could not read text: {exc}', file=sys.stderr)
        return 2
    if not text:
        print('No text to score.', file=sys.stderr)
        return 2
    if len(text.split()) < 50:
        print('Caution: short samples are less reliable; try 50+ words of English prose.', file=sys.stderr)
    kinds = list(MODELS) if args.model == 'both' else [args.model]
    for kind in kinds:
        title, path = MODELS[kind]
        if not (path / 'model.safetensors').is_file():
            print(f'{title}: weights not found in {path}.', file=sys.stderr)
            return 1
    for kind in kinds:
        title, path = MODELS[kind]
        print(f'Scoring with {title}…', file=sys.stderr, flush=True)
        try:
            report(kind, score_passages(text, path, kind))
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            print(f'Could not score text with {title}: {exc}', file=sys.stderr)
            return 1
        gc.collect()
    print('\nScores are shown separately. They are not the percentage of AI-written text or proof of authorship.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
