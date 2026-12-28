"""Optional verification of pinned public JSON metadata only. Never request model weights."""
import json,subprocess
from evidence import archive
REFS=[
    ('RedHatAI/Llama-3.1-8B-Instruct-speculator.eagle3','e888bb8aeacf3f5bd831d4ad44c73a01888b0b4c'),
    ('z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat','d3af30def9601abdd10810aba220d692f0e803f0')]

def fetch(url):
    return json.loads(subprocess.check_output(['curl','--max-time','30','--retry','2','-fsSL',url]))

def probe(name,rev):
    url=f'https://huggingface.co/api/models/{name}/revision/{rev}'
    cfg=f'https://huggingface.co/{name}/raw/{rev}/config.json'
    data=fetch(url)
    assert data['sha']==rev
    conf=fetch(cfg)
    sizes=data['safetensors']['parameters']
    settings=conf.get('transformer_layer_config',conf)
    return dict(name=name,arch=conf['architectures'][0],layers=settings['num_hidden_layers'],
        hidden_size=settings['hidden_size'],intermediate_size=settings['intermediate_size'],
        attention_heads=settings['num_attention_heads'],kv_heads=settings['num_key_value_heads'],
        draft_vocab=conf.get('draft_vocab_size'),block_size=conf.get('block_size'),
        bf16_elements=sizes['BF16'],int64_elements=sizes.get('I64',0),bool_elements=sizes.get('BOOL',0),
        metadata=url,config=cfg)
if __name__=='__main__':
    archive('metadata',[probe(*pair) for pair in REFS])
