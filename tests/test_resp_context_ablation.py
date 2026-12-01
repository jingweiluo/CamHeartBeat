import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest


def module():
    path = Path(__file__).resolve().parents[1]/'scripts'/'run_context_ablation.py'
    spec = importlib.util.spec_from_file_location('context_ablation_entrypoint', path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def fixture_index(tmp_path):
    cache = tmp_path/'original'; cache.mkdir()
    np.save(cache/'frames.npy', np.zeros((5,128,128,3),np.uint8))
    for name in ('times','resp','bvp','rppg'):
        np.save(cache/(name+'.npy'), np.arange(5,dtype=np.float32))
    (cache/'complete.json').write_text('{"original":"immutable"}')
    (cache/'rppg_provenance.json').write_text('{}')
    row = dict(id='original_identity', dataset='synthetic', subject='one', session='AS',
               split='train', cache_dir=str(cache),fs=30,n_frames=5,
               source_fingerprint='original_fingerprint',provenance={'unchanged': True})
    index = tmp_path/'index.json'; index.write_text(json.dumps({'records':[row]}))
    return index, cache, row


def test_context_copy_on_write_and_resume_integrity(tmp_path, monkeypatch):
    import shutil
    script = module()
    index, original, row = fixture_index(tmp_path)
    checkpoint = tmp_path/'weights.pt'; checkpoint.write_bytes(b'weights')
    # Symlink privilege is not needed for the parser/extraction unit test.
    monkeypatch.setattr(script, 'link_file', lambda a,b: shutil.copyfile(a,b))
    class Extractor:
        def predict(self, frames):
            assert self.chunk_length == 640 and self.stride == 320
            return np.linspace(0,1,len(frames),dtype=np.float32)
    old = (original/'rppg.npy').read_bytes()
    new = script.clone_context(index,tmp_path/'new',checkpoint,Extractor())
    payload = json.loads(new.read_text())
    output_row = payload['records'][0]
    assert output_row['id'] == row['id']
    assert output_row['source_fingerprint'] == row['source_fingerprint']
    assert output_row['provenance'] == row['provenance']
    folder = Path(output_row['cache_dir'])
    assert (folder/'complete.json').read_bytes() == (original/'complete.json').read_bytes()
    assert (original/'rppg.npy').read_bytes() == old
    assert json.loads((folder/'rppg_provenance.json').read_text())['chunk_frames'] == 640
    assert script.clone_context(index,tmp_path/'new',checkpoint,Extractor()) == new
    (original/'complete.json').write_text('{"changed":true}')
    with pytest.raises(ValueError,match='source'):
        script.clone_context(index,tmp_path/'new',checkpoint,Extractor())


def test_bad_extractor_shape_is_rejected(tmp_path, monkeypatch):
    import shutil
    script = module(); index,_,_ = fixture_index(tmp_path)
    checkpoint=tmp_path/'weights';checkpoint.write_bytes(b'a')
    monkeypatch.setattr(script,'link_file',lambda a,b:shutil.copyfile(a,b))
    class Wrong:
        def predict(self,frames): return np.zeros(4)
    with pytest.raises(ValueError,match='shape'):
        script.clone_context(index,tmp_path/'new',checkpoint,Wrong())


def test_frozen_budget_configs_and_baseline_denominator(tmp_path):
    script=module()
    args=script.parser().parse_args(['--index','index','--output',str(tmp_path),'--gpu','1'])
    configs=script.configurations(args,tmp_path/'index.json')
    assert configs['rppg_context640_32']['window_s']==32
    assert configs['rppg_context640_64']['window_s']==64
    assert configs['rppg_context640_64']['epochs']==100
    assert configs['video64_wave_spectral']['epochs']==30
    assert configs['video64_wave_spectral']['correlation_weight']==1
    rows=[dict(id=str(i),dataset='a',subject='one',session='test',start=i,stop=i+64,
               time_s=i,reference=float(10+i)) for i in range(3)]
    baseline=script.median_rows([dict(reference=7),dict(reference=9)],rows)
    assert len(baseline)==len(rows)
    assert [r['prediction'] for r in baseline]==[8,8,8]


@pytest.mark.skipif(os.environ.get('RUN_CONTEXT640_SMOKE')!='1',reason='opt-in actual 640-frame inference')
def test_actual_official_frontend_supports_640():
    import torch
    from respiration.models import RhythmFormerExtractor
    torch.set_num_threads(1)
    checkpoint=Path(__file__).resolve().parents[1]/'PreTrainedModels'/'UBFC_cross_RhythmFormer.pth'
    extractor=RhythmFormerExtractor(checkpoint,'cpu')
    extractor.chunk_length,extractor.stride=640,320
    frames=np.random.default_rng(5).integers(0,256,(640,128,128,3),dtype=np.uint8)
    values=extractor.predict(frames)
    assert values.shape==(640,) and np.isfinite(values).all() and values.std()>0
