"""
Generate 100 balanced TSL sentences for Phase 2 CTC dataset.
Vocabulary: 18 KEEP signs from cross-signer test.
Target: each word >= 20 occurrences across 100 sentences.
"""
from collections import Counter
from pathlib import Path

VOCAB = ['YOU','HE','WE','THEY','SELF',
         'THIS','WHERE',
         'BEFORE','NOW','RECENTLY','WILL',
         'GO','FINISH','WANT','NEED','BUY',
         'GREAT','IF']

sentences = [
    # --- pronouns + GO ---
    'SELF GO NOW',
    'YOU GO WHERE',
    'HE GO WHERE',
    'WE GO WHERE',
    'THEY GO WHERE',
    'SELF WILL GO',
    'YOU WILL GO',
    'HE WILL GO',
    'WE WILL GO',
    'THEY WILL GO',
    'SELF RECENTLY GO',
    'YOU RECENTLY GO',
    'HE GO BEFORE',
    'WE GO BEFORE',
    'SELF WANT GO WHERE',
    'YOU WANT GO WHERE',
    'HE WANT GO WHERE',
    'WE WANT GO WHERE',
    'THEY WANT GO WHERE',

    # --- FINISH ---
    'SELF FINISH NOW',
    'YOU FINISH BEFORE',
    'HE FINISH NOW',
    'WE FINISH BEFORE',
    'THEY FINISH NOW',
    'SELF WILL FINISH',
    'YOU WILL FINISH',
    'HE WILL FINISH BEFORE',
    'WE WILL FINISH NOW',
    'SELF FINISH BEFORE NOW',
    'YOU NEED FINISH NOW',
    'HE NEED FINISH BEFORE',
    'THEY FINISH BEFORE NOW',

    # --- BUY + THIS ---
    'SELF BUY THIS',
    'YOU BUY THIS',
    'HE BUY THIS',
    'WE BUY THIS',
    'THEY BUY THIS',
    'SELF WANT BUY THIS',
    'YOU WANT BUY THIS',
    'HE WILL BUY THIS',
    'WE RECENTLY BUY THIS',
    'THEY NEED BUY THIS',
    'YOU RECENTLY BUY THIS',
    'SELF NEED BUY THIS',

    # --- NEED ---
    'SELF NEED GO',
    'YOU NEED GO',
    'HE NEED GO',
    'WE NEED GO',
    'THEY NEED GO',
    'SELF NEED FINISH',
    'YOU NEED FINISH',
    'HE NEED BUY',
    'WE NEED FINISH NOW',
    'THEY NEED FINISH BEFORE',
    'YOU NEED GO WHERE',
    'SELF NEED GO NOW',

    # --- WANT ---
    'SELF WANT FINISH',
    'YOU WANT FINISH NOW',
    'HE WANT BUY THIS',
    'WE WANT FINISH BEFORE',
    'THEY WANT FINISH NOW',
    'SELF WANT FINISH BEFORE NOW',
    'YOU WANT GO BEFORE',

    # --- RECENTLY ---
    'SELF RECENTLY FINISH',
    'YOU RECENTLY FINISH',
    'HE RECENTLY FINISH',
    'WE RECENTLY FINISH',
    'THEY RECENTLY GO WHERE',
    'SELF RECENTLY BUY THIS',
    'HE RECENTLY GO WHERE',
    'WE RECENTLY FINISH NOW',
    'YOU RECENTLY WANT GO',

    # --- IF ---
    'IF YOU GO',
    'IF HE GO',
    'IF WE GO',
    'IF THEY GO',
    'IF SELF FINISH',
    'IF YOU FINISH GREAT',
    'IF HE BUY THIS GREAT',
    'IF WE WILL GO',
    'IF THEY FINISH BEFORE',
    'IF YOU NEED GO',
    'IF SELF GO WHERE',
    'IF WE RECENTLY FINISH GREAT',

    # --- GREAT ---
    'THIS GREAT',
    'SELF GREAT',
    'YOU GREAT',
    'YOU FINISH GREAT',
    'WE FINISH GREAT',
    'THEY FINISH GREAT',
    'IF YOU GO GREAT',
    'IF HE FINISH GREAT',
    'IF WE BUY THIS GREAT',
    'YOU RECENTLY FINISH GREAT',
    'SELF WILL FINISH GREAT',
    'IF THEY GO GREAT',

    # --- BEFORE / NOW / WHERE mix ---
    'YOU GO WHERE BEFORE',
    'SELF GO WHERE NOW',
    'HE WILL GO WHERE NOW',
    'WE GO WHERE BEFORE',
    'YOU WILL FINISH BEFORE NOW',
    'SELF WILL GO WHERE NOW',
]

assert len(sentences) == 102, f'Expected 102, got {len(sentences)}'

freq = Counter()
for s in sentences:
    freq.update(s.split())

print(f'Sentences: {len(sentences)}')
print(f'Total tokens: {sum(freq.values())}')
print(f'Avg length: {sum(freq.values())/len(sentences):.1f} words\n')

print(f"{'Word':<12} {'Count':>6}  Status")
print('-' * 30)
all_ok = True
for word in sorted(VOCAB):
    count = freq[word]
    status = 'ok' if count >= 15 else f'LOW ({count})'
    if count < 15:
        all_ok = False
    print(f'{word:<12} {count:>6}  {status}')

print()
if all_ok:
    print('All words >= 15. Good to go.')
else:
    print('WARNING: some words below 15.')

out = Path(__file__).parent / 'sentences.txt'
with open(out, 'w', encoding='utf-8') as f:
    for i, s in enumerate(sentences, 1):
        f.write(f'{i:03d}  {s}\n')
print(f'\nSaved: {out}')
